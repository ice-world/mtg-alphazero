package forge.ai.anvil;

import com.google.gson.Gson;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * In-JVM forward pass for AlphaZero Policy-Value Networks:
 * - Legacy linear 25/32/40/44-param baselines
 * - V1 Residual MLP (format = "alphazero_mlp_v1")
 * - V3 4-Seat Relational Attention + Target-Seat Binding (format = "alphazero_v3_attn")
 * - V4+Text Entity Cross-Attention + Target-Entity Binding (format = "alphazero_v4_entity")
 * Numerically matches PyTorch (< 1e-5 max abs diff) with zero IPC overhead.
 */
public final class AlphaZeroNet {
    public static final int STATE_DIM = EdhFeatures.STATE_DIM;
    public static final int GLOBAL_DIM = EdhFeatures.GLOBAL_DIM;
    public static final int OPP_SLOTS = EdhFeatures.OPP_SLOTS;
    public static final int OPP_DIM = EdhFeatures.OPP_DIM;
    public static final int ENTITY_DIM = EdhFeatures.ENTITY_DIM;
    public static final int ACTION_DIM = EdhFeatures.ACTION_DIM;
    private static final double LN_EPS = 1e-5;
    private static final Map<String, AlphaZeroNet> CACHE = new ConcurrentHashMap<>();

    private enum Arch { LINEAR, V1_MLP, V3_ATTN, V4_ENTITY, V5_ONNX }

    public static final class EncodedObs {
        final double[] hs;         // V1 encoded state [H]
        final double[][] seats;    // V3/V4 attended seat embeddings [4][H]
        final double[] tableCtx;   // V3/V4 table summary [H]
        final double[] seatAlive;  // [4]
        final double[][] entH;     // V4 encoded visible entities [E][H]
        final double[] entMean;    // V4 entity pool mean [H]
        public final OnnxV5Net.EncodedV5 v5; // V5 ONNX cached Transformer output

        EncodedObs(double[] hs, double[][] seats, double[] tableCtx, double[] seatAlive, double[][] entH, double[] entMean) {
            this(hs, seats, tableCtx, seatAlive, entH, entMean, null);
        }

        EncodedObs(double[] hs, double[][] seats, double[] tableCtx, double[] seatAlive, double[][] entH, double[] entMean, OnnxV5Net.EncodedV5 v5) {
            this.hs = hs;
            this.seats = seats;
            this.tableCtx = tableCtx;
            this.seatAlive = seatAlive;
            this.entH = entH;
            this.entMean = entMean;
            this.v5 = v5;
        }
    }

    private final Arch arch;
    private final OnnxV5Net onnxV5;
    private final int hiddenDim;
    private final int numHeads;
    private final int headDim;
    private final int stateDim;
    private final int entityDim;
    private final int actionDim;

    // Shared residual skip weights
    private final double[] skipW;

    // V1 MLP weights
    private final double[][] stateW1, stateW2, valW1, valW2;
    private final double[] stateB1, stateB2, stateLn1W, stateLn1B, stateLn2W, stateLn2B, valB1, valB2;

    // V3/V4 Seat-Attention weights
    private final double[][] selfW, oppW, oppCtxW, seatQkvW, seatOutProjW, seatFfnW1, seatFfnW2, winW1, winW2;
    private final double[] selfB, selfLnW, selfLnB, oppB, oppLnW, oppLnB, oppCtxB;
    private final double[] seatAttnLnW, seatAttnLnB, seatQkvB, seatOutProjB;
    private final double[] seatFfnLnW, seatFfnLnB, seatFfnB1, seatFfnB2, winB1, winB2;

    // V4 Entity Cross-Attention weights
    private final double[][] entW, entQProjW, entKvProjW, entOutProjW;
    private final double[] entB, entLnW, entLnB, entQLnW, entQLnB, entQProjB, entKvLnW, entKvLnB, entKvProjB, entOutProjB;

    // Policy head weights (fuseW is [H, 2H] in V1, [H, 4H] in V3, [H, 5H] in V4)
    private final double[][] actW, fuseW, polW;
    private final double[] actB, actLnW, actLnB, fuseB, polB;

    private AlphaZeroNet(OnnxV5Net v5Backend) {
        this.arch = Arch.V5_ONNX;
        this.onnxV5 = v5Backend;
        this.hiddenDim = v5Backend.hiddenDim;
        this.numHeads = v5Backend.numHeads;
        this.headDim = v5Backend.hiddenDim / Math.max(1, v5Backend.numHeads);
        this.stateDim = v5Backend.globalDim;
        this.entityDim = v5Backend.entityDim;
        this.actionDim = v5Backend.actionDim;
        this.skipW = null;
        this.stateW1 = this.stateW2 = this.valW1 = this.valW2 = null;
        this.stateB1 = this.stateB2 = this.stateLn1W = this.stateLn1B = this.stateLn2W = this.stateLn2B = this.valB1 = this.valB2 = null;
        this.selfW = this.oppW = this.oppCtxW = this.seatQkvW = this.seatOutProjW = this.seatFfnW1 = this.seatFfnW2 = this.winW1 = this.winW2 = null;
        this.selfB = this.selfLnW = this.selfLnB = this.oppB = this.oppLnW = this.oppLnB = this.oppCtxB = null;
        this.seatAttnLnW = this.seatAttnLnB = this.seatQkvB = this.seatOutProjB = null;
        this.seatFfnLnW = this.seatFfnLnB = this.seatFfnB1 = this.seatFfnB2 = this.winB1 = this.winB2 = null;
        this.entW = this.entQProjW = this.entKvProjW = this.entOutProjW = null;
        this.entB = this.entLnW = this.entLnB = this.entQLnW = this.entQLnB = this.entQProjB = this.entKvLnW = this.entKvLnB = this.entKvProjB = this.entOutProjB = null;
        this.actW = this.fuseW = this.polW = null;
        this.actB = this.actLnW = this.actLnB = this.fuseB = this.polB = null;
    }

    private AlphaZeroNet(double[] legacyWeights) {
        this.arch = Arch.LINEAR;
        this.onnxV5 = null;
        this.hiddenDim = 0;
        this.numHeads = 0;
        this.headDim = 0;
        this.stateDim = STATE_DIM;
        this.entityDim = 0;
        this.actionDim = ACTION_DIM;
        this.skipW = new double[ACTION_DIM];
        System.arraycopy(legacyWeights, 0, this.skipW, 0, Math.min(legacyWeights.length, ACTION_DIM));

        this.stateW1 = this.stateW2 = this.valW1 = this.valW2 = null;
        this.stateB1 = this.stateB2 = this.stateLn1W = this.stateLn1B = this.stateLn2W = this.stateLn2B = this.valB1 = this.valB2 = null;
        this.selfW = this.oppW = this.oppCtxW = this.seatQkvW = this.seatOutProjW = this.seatFfnW1 = this.seatFfnW2 = this.winW1 = this.winW2 = null;
        this.selfB = this.selfLnW = this.selfLnB = this.oppB = this.oppLnW = this.oppLnB = this.oppCtxB = null;
        this.seatAttnLnW = this.seatAttnLnB = this.seatQkvB = this.seatOutProjB = null;
        this.seatFfnLnW = this.seatFfnLnB = this.seatFfnB1 = this.seatFfnB2 = this.winB1 = this.winB2 = null;
        this.entW = this.entQProjW = this.entKvProjW = this.entOutProjW = null;
        this.entB = this.entLnW = this.entLnB = this.entQLnW = this.entQLnB = this.entQProjB = this.entKvLnW = this.entKvLnB = this.entKvProjB = this.entOutProjB = null;
        this.actW = this.fuseW = this.polW = null;
        this.actB = this.actLnW = this.actLnB = this.fuseB = this.polB = null;
    }

    private AlphaZeroNet(JsonObject root, Arch arch) {
        this.arch = arch;
        this.onnxV5 = null;
        this.hiddenDim = root.get("hidden_dim").getAsInt();
        JsonObject p = root.getAsJsonObject("params");
        this.skipW = vec(p, "skip_w");
        this.actionDim = root.get("action_dim").getAsInt();

        if (arch == Arch.V1_MLP) {
            this.stateDim = root.get("state_dim").getAsInt();
            this.entityDim = 0;
            this.numHeads = 0;
            this.headDim = 0;
            this.stateW1 = mat(p, "state_fc1.weight");
            this.stateB1 = vec(p, "state_fc1.bias");
            this.stateLn1W = vec(p, "state_ln1.weight");
            this.stateLn1B = vec(p, "state_ln1.bias");
            this.stateW2 = mat(p, "state_fc2.weight");
            this.stateB2 = vec(p, "state_fc2.bias");
            this.stateLn2W = vec(p, "state_ln2.weight");
            this.stateLn2B = vec(p, "state_ln2.bias");
            this.valW1 = mat(p, "val_fc1.weight");
            this.valB1 = vec(p, "val_fc1.bias");
            this.valW2 = mat(p, "val_fc2.weight");
            this.valB2 = vec(p, "val_fc2.bias");

            this.selfW = this.oppW = this.oppCtxW = this.seatQkvW = this.seatOutProjW = this.seatFfnW1 = this.seatFfnW2 = this.winW1 = this.winW2 = null;
            this.selfB = this.selfLnW = this.selfLnB = this.oppB = this.oppLnW = this.oppLnB = this.oppCtxB = null;
            this.seatAttnLnW = this.seatAttnLnB = this.seatQkvB = this.seatOutProjB = null;
            this.seatFfnLnW = this.seatFfnLnB = this.seatFfnB1 = this.seatFfnB2 = this.winB1 = this.winB2 = null;
            this.entW = this.entQProjW = this.entKvProjW = this.entOutProjW = null;
            this.entB = this.entLnW = this.entLnB = this.entQLnW = this.entQLnB = this.entQProjB = this.entKvLnW = this.entKvLnB = this.entKvProjB = this.entOutProjB = null;
        } else {
            this.stateDim = root.get("global_dim").getAsInt();
            int oSlots = root.get("opp_slots").getAsInt();
            int oDim = root.get("opp_dim").getAsInt();
            if (stateDim != GLOBAL_DIM || oSlots != OPP_SLOTS || oDim != OPP_DIM) {
                throw new IllegalArgumentException("Seat dims mismatch: (" + stateDim + "," + oSlots + "," + oDim + ")");
            }
            this.numHeads = root.has("num_heads") ? root.get("num_heads").getAsInt() : 4;
            this.headDim = this.hiddenDim / this.numHeads;

            this.stateW1 = this.stateW2 = this.valW1 = this.valW2 = null;
            this.stateB1 = this.stateB2 = this.stateLn1W = this.stateLn1B = this.stateLn2W = this.stateLn2B = this.valB1 = this.valB2 = null;

            this.selfW = mat(p, "self_fc.weight");
            this.selfB = vec(p, "self_fc.bias");
            this.selfLnW = vec(p, "self_ln.weight");
            this.selfLnB = vec(p, "self_ln.bias");
            this.oppW = mat(p, "opp_fc.weight");
            this.oppB = vec(p, "opp_fc.bias");
            this.oppLnW = vec(p, "opp_ln.weight");
            this.oppLnB = vec(p, "opp_ln.bias");
            this.oppCtxW = mat(p, "opp_ctx_fc.weight");
            this.oppCtxB = vec(p, "opp_ctx_fc.bias");

            this.seatAttnLnW = vec(p, "seat_attn_ln.weight");
            this.seatAttnLnB = vec(p, "seat_attn_ln.bias");
            this.seatQkvW = mat(p, "seat_qkv.weight");
            this.seatQkvB = vec(p, "seat_qkv.bias");
            this.seatOutProjW = mat(p, "seat_out_proj.weight");
            this.seatOutProjB = vec(p, "seat_out_proj.bias");
            this.seatFfnLnW = vec(p, "seat_ffn_ln.weight");
            this.seatFfnLnB = vec(p, "seat_ffn_ln.bias");
            this.seatFfnW1 = mat(p, "seat_ffn_fc1.weight");
            this.seatFfnB1 = vec(p, "seat_ffn_fc1.bias");
            this.seatFfnW2 = mat(p, "seat_ffn_fc2.weight");
            this.seatFfnB2 = vec(p, "seat_ffn_fc2.bias");

            this.winW1 = mat(p, "win_fc1.weight");
            this.winB1 = vec(p, "win_fc1.bias");
            this.winW2 = mat(p, "win_fc2.weight");
            this.winB2 = vec(p, "win_fc2.bias");

            if (arch == Arch.V4_ENTITY) {
                this.entityDim = root.get("entity_dim").getAsInt();
                this.entW = mat(p, "ent_fc.weight");
                this.entB = vec(p, "ent_fc.bias");
                this.entLnW = vec(p, "ent_ln.weight");
                this.entLnB = vec(p, "ent_ln.bias");
                this.entQLnW = vec(p, "ent_q_ln.weight");
                this.entQLnB = vec(p, "ent_q_ln.bias");
                this.entQProjW = mat(p, "ent_q_proj.weight");
                this.entQProjB = vec(p, "ent_q_proj.bias");
                this.entKvLnW = vec(p, "ent_kv_ln.weight");
                this.entKvLnB = vec(p, "ent_kv_ln.bias");
                this.entKvProjW = mat(p, "ent_kv_proj.weight");
                this.entKvProjB = vec(p, "ent_kv_proj.bias");
                this.entOutProjW = mat(p, "ent_out_proj.weight");
                this.entOutProjB = vec(p, "ent_out_proj.bias");
            } else {
                this.entityDim = 0;
                this.entW = this.entQProjW = this.entKvProjW = this.entOutProjW = null;
                this.entB = this.entLnW = this.entLnB = this.entQLnW = this.entQLnB = this.entQProjB = this.entKvLnW = this.entKvLnB = this.entKvProjB = this.entOutProjB = null;
            }
        }

        this.actW = mat(p, "act_fc.weight");
        this.actB = vec(p, "act_fc.bias");
        this.actLnW = vec(p, "act_ln.weight");
        this.actLnB = vec(p, "act_ln.bias");
        this.fuseW = mat(p, "fuse_fc.weight");
        this.fuseB = vec(p, "fuse_fc.bias");
        this.polW = mat(p, "pol_fc.weight");
        this.polB = vec(p, "pol_fc.bias");
    }

    public static AlphaZeroNet load(String spec) {
        return CACHE.computeIfAbsent(spec, AlphaZeroNet::loadUncached);
    }

    public static AlphaZeroNet loadUncached(String spec) {
        if (spec == null || spec.isBlank() || spec.equals("default")) {
            return new AlphaZeroNet(defaultLinearWeights());
        }
        if (spec.contains(",") && !spec.endsWith(".json")) {
            String[] parts = spec.split(",");
            double[] w = new double[parts.length];
            for (int i = 0; i < parts.length; i++) w[i] = Double.parseDouble(parts[i].trim());
            return new AlphaZeroNet(w);
        }
        try {
            Path specPath = Path.of(spec);
            String text = Files.readString(specPath);
            JsonObject obj = JsonParser.parseString(text).getAsJsonObject();
            String fmt = obj.has("format") ? obj.get("format").getAsString() : "linear";
            if ("alphazero_v5_onnx".equals(fmt)) {
                return new AlphaZeroNet(new OnnxV5Net(specPath, obj));
            }
            if ("alphazero_v4_entity".equals(fmt)) {
                return new AlphaZeroNet(obj, Arch.V4_ENTITY);
            }
            if ("alphazero_v3_attn".equals(fmt)) {
                return new AlphaZeroNet(obj, Arch.V3_ATTN);
            }
            if ("alphazero_mlp_v1".equals(fmt)) {
                return new AlphaZeroNet(obj, Arch.V1_MLP);
            }
            if (obj.has("weights")) {
                return new AlphaZeroNet(vec(obj, "weights"));
            }
            throw new IllegalArgumentException("Unsupported model JSON format: " + fmt);
        } catch (IOException e) {
            throw new IllegalStateException("Failed to load model: " + spec, e);
        }
    }

    private static double[] defaultLinearWeights() {
        return new double[] {
            2.0, -1.8, 3.0, 1.8, 1.5, 1.2, 0.2, -0.5, 1.4, -0.2, 0.5,
            1.8, 1.6, 1.0, 1.6, 0.4, 2.1, -1.6, 0.1, -0.5, 0.7, -0.2, 1.1, 1.1, -0.8,
            -0.35, 0.45, 0.6, 0.35, 0.2, 0.5, 0.0,
            0.5, 0.0, 0.4, 0.25, 0.4, -0.1, 0.35, 0.0,
            0.25, 0.20, 0.35, 0.45
        };
    }

    public boolean isLinearOnly() {
        return arch == Arch.LINEAR;
    }

    public boolean isV3() {
        return arch == Arch.V3_ATTN || arch == Arch.V4_ENTITY || arch == Arch.V5_ONNX;
    }

    public boolean isV4() {
        return arch == Arch.V4_ENTITY || arch == Arch.V5_ONNX;
    }

    public boolean isV5() {
        return arch == Arch.V5_ONNX;
    }

    public boolean isV8() {
        return arch == Arch.V5_ONNX && onnxV5 != null
            && (onnxV5.oppDim >= EdhFeatures.V8_OPP_DIM || onnxV5.beliefDim >= EdhFeatures.V8_BELIEF_DIM);
    }

    public boolean isV9() {
        return arch == Arch.V5_ONNX && onnxV5 != null && onnxV5.isV9();
    }

    public int globalDim() {
        if (arch == Arch.V5_ONNX && onnxV5 != null) return onnxV5.globalDim;
        return stateDim;
    }

    public int oppDim() {
        if (arch == Arch.V5_ONNX && onnxV5 != null) return onnxV5.oppDim;
        return OPP_DIM;
    }

    public int entityDim() {
        if (arch == Arch.V5_ONNX && onnxV5 != null) return onnxV5.entityDim;
        return entityDim;
    }

    public int deckDim() {
        if (arch == Arch.V5_ONNX && onnxV5 != null) return onnxV5.deckDim;
        return 0;
    }

    public int beliefDim() {
        if (arch == Arch.V5_ONNX && onnxV5 != null) return onnxV5.beliefDim;
        return 0;
    }

    public int actionDim() {
        return actionDim;
    }

    public double[][] oppDeckBeliefFromEncoded(EncodedObs enc) {
        if (arch == Arch.V5_ONNX && enc != null && enc.v5 != null) return enc.v5.oppDeckBelief;
        return null;
    }

    public double[][] oppHandSemFromEncoded(EncodedObs enc) {
        if (arch == Arch.V5_ONNX && enc != null && enc.v5 != null) return enc.v5.oppHandSem;
        return null;
    }

    public EncodedObs[] encodeObservationsBatch(List<EdhFeatures.Observation> batch) {
        if (batch == null || batch.isEmpty()) return new EncodedObs[0];
        if (arch == Arch.V5_ONNX && onnxV5 != null && batch.size() > 1) {
            OnnxV5Net.EncodedV5[] v5s = onnxV5.encodeBatch(batch);
            EncodedObs[] out = new EncodedObs[v5s.length];
            for (int i = 0; i < v5s.length; i++) {
                EdhFeatures.Observation o = batch.get(i);
                out[i] = new EncodedObs(null, null, null, o != null ? o.seatAlive : null, null, null, v5s[i]);
            }
            return out;
        }
        EncodedObs[] out = new EncodedObs[batch.size()];
        for (int i = 0; i < batch.size(); i++) {
            out[i] = encodeObservation(batch.get(i));
        }
        return out;
    }

    public EncodedObs encodeObservation(EdhFeatures.Observation obs) {
        if (arch == Arch.V5_ONNX) {
            OnnxV5Net.EncodedV5 v5 = onnxV5.encode(obs);
            return new EncodedObs(null, null, null, obs.seatAlive, null, null, v5);
        }
        if (arch == Arch.LINEAR) {
            return new EncodedObs(null, null, null, obs.seatAlive, null, null);
        }
        if (arch == Arch.V1_MLP) {
            double[] hs = encodeStateV1(obs.globalState);
            return new EncodedObs(hs, null, null, obs.seatAlive, null, null);
        }

        // V3/V4 Seat Encoders
        double[] e0 = siluInPlace(layerNormInPlace(linear(selfW, selfB, obs.globalState, stateDim), selfLnW, selfLnB));
        double[] ctx = linear(oppCtxW, oppCtxB, e0, hiddenDim);
        double[][] seats = new double[4][hiddenDim];
        seats[0] = e0;
        for (int j = 0; j < OPP_SLOTS; j++) {
            double alive = obs.seatAlive[j + 1];
            if (alive > 0.5) {
                double[] oj = linear(oppW, oppB, obs.opponents[j], OPP_DIM);
                for (int d = 0; d < hiddenDim; d++) oj[d] += ctx[d];
                seats[j + 1] = siluInPlace(layerNormInPlace(oj, oppLnW, oppLnB));
            }
        }

        // V4 Entity Encoding + Seat-to-Entity Cross-Attention
        double[][] entH = null;
        double[] entMean = null;
        if (arch == Arch.V4_ENTITY) {
            int nEnt = obs.entities != null ? obs.entities.length : 0;
            entH = new double[nEnt][hiddenDim];
            entMean = new double[hiddenDim];
            if (nEnt > 0) {
                for (int e = 0; e < nEnt; e++) {
                    double[] eh = siluInPlace(layerNormInPlace(linear(entW, entB, obs.entities[e], entityDim), entLnW, entLnB));
                    entH[e] = eh;
                    for (int d = 0; d < hiddenDim; d++) entMean[d] += eh[d];
                }
                double invE = 1.0 / nEnt;
                for (int d = 0; d < hiddenDim; d++) entMean[d] *= invE;

                double[][] eq = new double[4][hiddenDim];
                for (int i = 0; i < 4; i++) {
                    eq[i] = linear(entQProjW, entQProjB, layerNormCopy(seats[i], entQLnW, entQLnB), hiddenDim);
                }
                double[][] ek = new double[nEnt][hiddenDim];
                double[][] ev = new double[nEnt][hiddenDim];
                for (int e = 0; e < nEnt; e++) {
                    double[] kv = linear(entKvProjW, entKvProjB, layerNormCopy(entH[e], entKvLnW, entKvLnB), hiddenDim);
                    System.arraycopy(kv, 0, ek[e], 0, hiddenDim);
                    System.arraycopy(kv, hiddenDim, ev[e], 0, hiddenDim);
                }

                double scale = 1.0 / Math.sqrt(headDim);
                double[] eScores = new double[nEnt];
                double[][] seatsAfterCross = new double[4][hiddenDim];
                for (int i = 0; i < 4; i++) {
                    double[] headOut = new double[hiddenDim];
                    for (int h = 0; h < numHeads; h++) {
                        int off = h * headDim;
                        for (int e = 0; e < nEnt; e++) {
                            double dot = 0.0;
                            for (int d = 0; d < headDim; d++) dot += eq[i][off + d] * ek[e][off + d];
                            eScores[e] = dot * scale;
                        }
                        double[] attn = softmax(eScores);
                        for (int d = 0; d < headDim; d++) {
                            double acc = 0.0;
                            for (int e = 0; e < nEnt; e++) acc += attn[e] * ev[e][off + d];
                            headOut[off + d] = acc;
                        }
                    }
                    double[] proj = linear(entOutProjW, entOutProjB, headOut, hiddenDim);
                    double alive = obs.seatAlive[i];
                    for (int d = 0; d < hiddenDim; d++) {
                        seatsAfterCross[i][d] = (seats[i][d] + proj[d]) * alive;
                    }
                }
                seats = seatsAfterCross;
            }
        }

        // Multi-Head Self-Attention over 4 seats
        double[][] q = new double[4][hiddenDim];
        double[][] k = new double[4][hiddenDim];
        double[][] v = new double[4][hiddenDim];
        for (int i = 0; i < 4; i++) {
            double[] x = layerNormCopy(seats[i], seatAttnLnW, seatAttnLnB);
            double[] qkv = linear(seatQkvW, seatQkvB, x, hiddenDim);
            System.arraycopy(qkv, 0, q[i], 0, hiddenDim);
            System.arraycopy(qkv, hiddenDim, k[i], 0, hiddenDim);
            System.arraycopy(qkv, 2 * hiddenDim, v[i], 0, hiddenDim);
        }

        double scale = 1.0 / Math.sqrt(headDim);
        double[][] seatsAfterAttn = new double[4][hiddenDim];
        double[] scores = new double[4];
        for (int i = 0; i < 4; i++) {
            double[] headOut = new double[hiddenDim];
            for (int h = 0; h < numHeads; h++) {
                int off = h * headDim;
                for (int j = 0; j < 4; j++) {
                    if (obs.seatAlive[j] > 0.5) {
                        double dot = 0.0;
                        for (int d = 0; d < headDim; d++) dot += q[i][off + d] * k[j][off + d];
                        scores[j] = dot * scale;
                    } else {
                        scores[j] = -1e9;
                    }
                }
                double[] attn = softmax(scores);
                for (int d = 0; d < headDim; d++) {
                    double acc = 0.0;
                    for (int j = 0; j < 4; j++) acc += attn[j] * v[j][off + d];
                    headOut[off + d] = acc;
                }
            }
            double[] proj = linear(seatOutProjW, seatOutProjB, headOut, hiddenDim);
            for (int d = 0; d < hiddenDim; d++) seatsAfterAttn[i][d] = seats[i][d] + proj[d];
        }

        // Pre-LN FFN + final alive mask
        double[][] seatsFinal = new double[4][hiddenDim];
        for (int i = 0; i < 4; i++) {
            double[] fx = layerNormCopy(seatsAfterAttn[i], seatFfnLnW, seatFfnLnB);
            double[] fh = siluInPlace(linear(seatFfnW1, seatFfnB1, fx, hiddenDim));
            double[] fo = linear(seatFfnW2, seatFfnB2, fh, 2 * hiddenDim);
            double alive = obs.seatAlive[i];
            for (int d = 0; d < hiddenDim; d++) {
                seatsFinal[i][d] = (seatsAfterAttn[i][d] + fo[d]) * alive;
            }
        }

        double aliveOppCnt = Math.max(1.0, obs.seatAlive[1] + obs.seatAlive[2] + obs.seatAlive[3]);
        double[] tableCtx = new double[hiddenDim];
        for (int d = 0; d < hiddenDim; d++) {
            tableCtx[d] = seatsFinal[0][d] + (seatsFinal[1][d] + seatsFinal[2][d] + seatsFinal[3][d]) / aliveOppCnt;
        }
        return new EncodedObs(null, seatsFinal, tableCtx, obs.seatAlive, entH, entMean);
    }

    public double[] seatWinProbsFromEncoded(EncodedObs enc) {
        if (arch == Arch.V5_ONNX) {
            return (enc != null && enc.v5 != null) ? enc.v5.seatWinProbs : null;
        }
        if (!isV3() || enc == null || enc.seats == null) return null;
        double[] winLogits = new double[4];
        for (int s = 0; s < 4; s++) {
            if (enc.seatAlive[s] > 0.5) {
                double[] vh = siluInPlace(linear(winW1, winB1, enc.seats[s], hiddenDim));
                winLogits[s] = linear(winW2, winB2, vh, vh.length)[0];
            } else {
                winLogits[s] = -1e9;
            }
        }
        return softmax(winLogits);
    }

    public double valueFromEncoded(EncodedObs enc) {
        if (arch == Arch.LINEAR || enc == null) return 0.0;
        if (arch == Arch.V5_ONNX) {
            return enc.v5 != null ? enc.v5.value : 0.0;
        }
        if (arch == Arch.V1_MLP) {
            return valueFromEncodedV1(enc.hs);
        }
        double[] probs = seatWinProbsFromEncoded(enc);
        return 2.0 * probs[0] - 1.0;
    }

    public OnnxV5Net.PointerResult scorePointerStep(
        EncodedObs enc, float[] arCtx, List<double[]> actions, List<Double> offsets,
        List<Integer> targetSeats, List<Integer> targetEntities
    ) {
        if (arch != Arch.V5_ONNX || enc == null || enc.v5 == null) {
            throw new IllegalStateException("scorePointerStep requires a V5 ONNX model and EncodedObs");
        }
        return onnxV5.pointerStep(enc.v5, arCtx, actions, offsets, targetSeats, targetEntities);
    }

    public double evaluateValue(EdhFeatures.Observation obs) {
        if (arch == Arch.LINEAR) return 0.0;
        return valueFromEncoded(encodeObservation(obs));
    }

    public double[] scoreActions(
        EdhFeatures.Observation obs, List<double[]> actions, List<Double> offsets, List<Integer> targetSeats
    ) {
        return scoreActionsEncoded(encodeObservation(obs), actions, offsets, targetSeats, null);
    }

    public double[] scoreActions(
        EdhFeatures.Observation obs, List<double[]> actions, List<Double> offsets, List<Integer> targetSeats, List<Integer> targetEntities
    ) {
        return scoreActionsEncoded(encodeObservation(obs), actions, offsets, targetSeats, targetEntities);
    }

    public double[] scoreActionsEncoded(
        EncodedObs enc, List<double[]> actions, List<Double> offsets, List<Integer> targetSeats
    ) {
        return scoreActionsEncoded(enc, actions, offsets, targetSeats, null);
    }

    public double[] scoreActionsEncoded(
        EncodedObs enc, List<double[]> actions, List<Double> offsets, List<Integer> targetSeats, List<Integer> targetEntities
    ) {
        if (arch == Arch.V5_ONNX) {
            return onnxV5.pointerStep(enc.v5, null, actions, offsets, targetSeats, targetEntities).logits;
        }
        int n = actions.size();
        double[] logits = new double[n];
        if (arch == Arch.LINEAR) {
            for (int i = 0; i < n; i++) {
                double[] a = actions.get(i);
                double z = offsets != null ? offsets.get(i) : 0.0;
                int len = Math.min(a.length, skipW.length);
                for (int k = 0; k < len; k++) z += skipW[k] * a[k];
                logits[i] = z;
            }
            return logits;
        }
        if (arch == Arch.V1_MLP) {
            return scoreActionsEncodedV1(enc.hs, actions, offsets);
        }

        // V3 & V4 Policy Head
        double[][] haList = new double[n][hiddenDim];
        double[] menuMean = new double[hiddenDim];
        for (int i = 0; i < n; i++) {
            double[] ha = siluInPlace(layerNormInPlace(linear(actW, actB, actions.get(i), actionDim), actLnW, actLnB));
            haList[i] = ha;
            for (int d = 0; d < hiddenDim; d++) menuMean[d] += ha[d];
        }
        if (n > 0) {
            double invN = 1.0 / n;
            for (int d = 0; d < hiddenDim; d++) menuMean[d] *= invN;
        }

        boolean v4 = (arch == Arch.V4_ENTITY);
        int fuseInDim = v4 ? 5 * hiddenDim : 4 * hiddenDim;
        double[] concat = new double[fuseInDim];
        System.arraycopy(enc.seats[0], 0, concat, 0, hiddenDim);
        double[] pw = polW[0];
        int nEnt = (v4 && enc.entH != null) ? enc.entH.length : 0;

        for (int i = 0; i < n; i++) {
            double[] a = actions.get(i);
            double skip = offsets != null ? offsets.get(i) : 0.0;
            int len = Math.min(a.length, actionDim);
            for (int k = 0; k < len; k++) skip += skipW[k] * a[k];

            int tgtS = (targetSeats != null && i < targetSeats.size()) ? targetSeats.get(i) : -1;
            double[] uTgtS = (tgtS >= 0 && tgtS < 4) ? enc.seats[tgtS] : enc.tableCtx;
            System.arraycopy(uTgtS, 0, concat, hiddenDim, hiddenDim);

            int haOff;
            if (v4) {
                int tgtE = (targetEntities != null && i < targetEntities.size()) ? targetEntities.get(i) : -1;
                double[] uTgtE = (tgtE >= 0 && tgtE < nEnt) ? enc.entH[tgtE] : enc.entMean;
                System.arraycopy(uTgtE, 0, concat, 2 * hiddenDim, hiddenDim);
                haOff = 3 * hiddenDim;
            } else {
                haOff = 2 * hiddenDim;
            }

            double[] ha = haList[i];
            System.arraycopy(ha, 0, concat, haOff, hiddenDim);
            int relOff = haOff + hiddenDim;
            for (int d = 0; d < hiddenDim; d++) concat[relOff + d] = ha[d] - menuMean[d];

            double[] z = siluInPlace(linear(fuseW, fuseB, concat, fuseInDim));
            double mlpLogit = polB[0];
            for (int j = 0; j < hiddenDim; j++) mlpLogit += pw[j] * z[j];
            logits[i] = skip + mlpLogit;
        }
        return logits;
    }

    // ---- Legacy V1 helper methods (kept intact for V1 checkpoint loading & parity tests) ----

    public double[] encodeStateV1(double[] state) {
        if (arch != Arch.V1_MLP) return null;
        double[] h1 = siluInPlace(layerNormInPlace(linear(stateW1, stateB1, state, stateDim), stateLn1W, stateLn1B));
        double[] h2 = siluInPlace(layerNormInPlace(linear(stateW2, stateB2, h1, hiddenDim), stateLn2W, stateLn2B));
        for (int i = 0; i < hiddenDim; i++) h2[i] += h1[i];
        return h2;
    }

    public double valueFromEncodedV1(double[] hs) {
        if (arch != Arch.V1_MLP || hs == null) return 0.0;
        double[] vh = siluInPlace(linear(valW1, valB1, hs, hiddenDim));
        double[] vo = linear(valW2, valB2, vh, vh.length);
        return Math.tanh(vo[0]);
    }

    public double[] scoreActionsEncodedV1(double[] hs, List<double[]> actions, List<Double> offsets) {
        int n = actions.size();
        double[] logits = new double[n];
        double[] concat = new double[2 * hiddenDim];
        if (hs != null) System.arraycopy(hs, 0, concat, 0, hiddenDim);
        double[] pw = polW[0];
        for (int i = 0; i < n; i++) {
            double[] a = actions.get(i);
            double skip = offsets != null ? offsets.get(i) : 0.0;
            int len = Math.min(a.length, actionDim);
            for (int k = 0; k < len; k++) skip += skipW[k] * a[k];
            double[] ha = siluInPlace(layerNormInPlace(linear(actW, actB, a, actionDim), actLnW, actLnB));
            System.arraycopy(ha, 0, concat, hiddenDim, hiddenDim);
            double[] z = siluInPlace(linear(fuseW, fuseB, concat, 2 * hiddenDim));
            double mlpLogit = polB[0];
            for (int j = 0; j < hiddenDim; j++) mlpLogit += pw[j] * z[j];
            logits[i] = skip + mlpLogit;
        }
        return logits;
    }

    public static double[] logSoftmax(double[] logits) {
        int n = logits.length;
        double peak = Double.NEGATIVE_INFINITY;
        for (double v : logits) if (v > peak) peak = v;
        double sumExp = 0.0;
        for (double v : logits) sumExp += Math.exp(v - peak);
        double lse = peak + Math.log(Math.max(1e-300, sumExp));
        double[] out = new double[n];
        for (int i = 0; i < n; i++) out[i] = logits[i] - lse;
        return out;
    }

    /**
     * Exact Java mirror of Python hierarchical_log_softmax(logits, group_ids).
     */
    public static double[] hierarchicalLogSoftmax(double[] logits, List<Integer> groupIds) {
        int n = logits.length;
        if (groupIds == null || groupIds.size() != n) {
            return logSoftmax(logits);
        }
        java.util.LinkedHashMap<Integer, java.util.List<Integer>> groups = new java.util.LinkedHashMap<>();
        for (int i = 0; i < n; i++) {
            groups.computeIfAbsent(groupIds.get(i), k -> new java.util.ArrayList<>()).add(i);
        }
        if (groups.size() == n) {
            return logSoftmax(logits);
        }

        double[] logPWithin = new double[n];
        int numGroups = groups.size();
        double[] grpScores = new double[numGroups];
        int[] itemToGrpIdx = new int[n];
        int gIdx = 0;
        for (java.util.List<Integer> members : groups.values()) {
            double peak = Double.NEGATIVE_INFINITY;
            for (int idx : members) {
                if (logits[idx] > peak) peak = logits[idx];
            }
            double sumExp = 0.0;
            for (int idx : members) sumExp += Math.exp(logits[idx] - peak);
            double lse = peak + Math.log(Math.max(1e-300, sumExp));
            double expected = 0.0;
            for (int idx : members) {
                double lp = logits[idx] - lse;
                logPWithin[idx] = lp;
                expected += Math.exp(lp) * logits[idx];
                itemToGrpIdx[idx] = gIdx;
            }
            grpScores[gIdx] = expected;
            gIdx++;
        }
        double[] logPGrp = logSoftmax(grpScores);
        double[] out = new double[n];
        for (int i = 0; i < n; i++) {
            out[i] = logPGrp[itemToGrpIdx[i]] + logPWithin[i];
        }
        return out;
    }

    public static double[] expProbs(double[] logProbs) {
        int n = logProbs.length;
        double[] probs = new double[n];
        double sum = 0.0;
        for (int i = 0; i < n; i++) {
            probs[i] = Math.exp(logProbs[i]);
            sum += probs[i];
        }
        if (sum <= 0.0 || !Double.isFinite(sum)) {
            for (int i = 0; i < n; i++) probs[i] = 1.0 / n;
            return probs;
        }
        for (int i = 0; i < n; i++) probs[i] /= sum;
        return probs;
    }

    public static double[] softmax(double[] logits) {
        int n = logits.length;
        double peak = Double.NEGATIVE_INFINITY;
        for (double v : logits) if (v > peak) peak = v;
        double[] probs = new double[n];
        double sum = 0.0;
        for (int i = 0; i < n; i++) {
            probs[i] = Math.exp(logits[i] - peak);
            sum += probs[i];
        }
        if (sum <= 0.0 || !Double.isFinite(sum)) {
            for (int i = 0; i < n; i++) probs[i] = 1.0 / n;
            return probs;
        }
        for (int i = 0; i < n; i++) probs[i] /= sum;
        return probs;
    }

    private static double[] linear(double[][] w, double[] b, double[] x, int inDim) {
        int outDim = w.length;
        double[] y = new double[outDim];
        for (int i = 0; i < outDim; i++) {
            double[] row = w[i];
            double acc = b[i];
            int lim = Math.min(inDim, Math.min(row.length, x.length));
            for (int j = 0; j < lim; j++) acc += row[j] * x[j];
            y[i] = acc;
        }
        return y;
    }

    private static double[] layerNormCopy(double[] src, double[] gamma, double[] beta) {
        double[] x = new double[src.length];
        System.arraycopy(src, 0, x, 0, src.length);
        return layerNormInPlace(x, gamma, beta);
    }

    private static double[] layerNormInPlace(double[] x, double[] gamma, double[] beta) {
        int n = x.length;
        double mean = 0.0;
        for (double v : x) mean += v;
        mean /= n;
        double var = 0.0;
        for (double v : x) {
            double d = v - mean;
            var += d * d;
        }
        var /= n;
        double invStd = 1.0 / Math.sqrt(var + LN_EPS);
        for (int i = 0; i < n; i++) {
            x[i] = ((x[i] - mean) * invStd) * gamma[i] + beta[i];
        }
        return x;
    }

    private static double[] siluInPlace(double[] x) {
        for (int i = 0; i < x.length; i++) {
            double v = x[i];
            x[i] = v / (1.0 + Math.exp(-v));
        }
        return x;
    }

    private static double[] vec(JsonObject obj, String key) {
        JsonArray arr = obj.getAsJsonArray(key);
        double[] out = new double[arr.size()];
        for (int i = 0; i < out.length; i++) out[i] = arr.get(i).getAsDouble();
        return out;
    }

    private static double[][] mat(JsonObject obj, String key) {
        JsonArray rows = obj.getAsJsonArray(key);
        double[][] out = new double[rows.size()][];
        for (int i = 0; i < rows.size(); i++) {
            JsonArray row = rows.get(i).getAsJsonArray();
            out[i] = new double[row.size()];
            for (int j = 0; j < row.size(); j++) out[i][j] = row.get(j).getAsDouble();
        }
        return out;
    }

    /** Standalone CLI parity verification entry point supporting V1, V3, and V4 models. */
    public static void main(String[] args) throws Exception {
        if (args.length != 2) {
            System.err.println("Usage: AlphaZeroNet <model.json> <input.json>");
            System.exit(2);
        }
        AlphaZeroNet net = loadUncached(args[0]);
        JsonObject inp = JsonParser.parseString(Files.readString(Path.of(args[1]))).getAsJsonObject();

        JsonArray actsArr = inp.getAsJsonArray("actions");
        java.util.ArrayList<double[]> actions = new java.util.ArrayList<>();
        for (JsonElement el : actsArr) {
            JsonArray row = el.getAsJsonArray();
            double[] a = new double[row.size()];
            for (int j = 0; j < row.size(); j++) a[j] = row.get(j).getAsDouble();
            actions.add(a);
        }
        java.util.ArrayList<Double> offsets = new java.util.ArrayList<>();
        for (JsonElement el : inp.getAsJsonArray("offsets")) offsets.add(el.getAsDouble());

        Gson gson = new Gson();
        if (net.isV3()) {
            double[] globalState = vec(inp, "global_state");
            double[][] opponents = mat(inp, "opponents");
            double[] seatAlive = vec(inp, "seat_alive");
            double[][] entities = inp.has("entities") ? mat(inp, "entities") : new double[0][0];
            java.util.ArrayList<Integer> targetSeats = new java.util.ArrayList<>();
            if (inp.has("target_seats")) {
                for (JsonElement el : inp.getAsJsonArray("target_seats")) targetSeats.add(el.getAsInt());
            }
            java.util.ArrayList<Integer> targetEntities = null;
            if (inp.has("target_entities")) {
                targetEntities = new java.util.ArrayList<>();
                for (JsonElement el : inp.getAsJsonArray("target_entities")) targetEntities.add(el.getAsInt());
            }
            java.util.ArrayList<Integer> groupIds = null;
            if (inp.has("group_ids")) {
                groupIds = new java.util.ArrayList<>();
                for (JsonElement el : inp.getAsJsonArray("group_ids")) groupIds.add(el.getAsInt());
            }
            EdhFeatures.Observation obs = new EdhFeatures.Observation(globalState, opponents, seatAlive, entities, new int[entities.length], 0, 0);
            if (inp.has("self_deck")) {
                obs.selfDeck = vec(inp, "self_deck");
            }
            EncodedObs enc = net.encodeObservation(obs);
            double[] seatWinProbs = net.seatWinProbsFromEncoded(enc);
            double value = net.valueFromEncoded(enc);
            double[] logits = net.scoreActionsEncoded(enc, actions, offsets, targetSeats, targetEntities);
            double[] logProbs = hierarchicalLogSoftmax(logits, groupIds);
            double[] probs = expProbs(logProbs);
            java.util.LinkedHashMap<String, Object> out = new java.util.LinkedHashMap<>();
            out.put("value", value);
            out.put("seat_win_probs", seatWinProbs);
            if (net.isV5() && enc.v5 != null && enc.v5.oppBeliefProbs != null) {
                out.put("opp_belief_probs", enc.v5.oppBeliefProbs);
            }
            if (net.isV9() && enc.v5 != null) {
                if (enc.v5.oppDeckBelief != null) out.put("opp_deck_belief", enc.v5.oppDeckBelief);
                if (enc.v5.oppHandSem != null) out.put("opp_hand_sem", enc.v5.oppHandSem);
            }
            out.put("logits", logits);
            out.put("log_probs", logProbs);
            out.put("probs", probs);
            if (net.isV5() && inp.has("ar_steps")) {
                java.util.ArrayList<double[]> stepLogits = new java.util.ArrayList<>();
                float[] curAr = enc.v5.initArCtx;
                for (JsonElement stepEl : inp.getAsJsonArray("ar_steps")) {
                    JsonObject st = stepEl.getAsJsonObject();
                    java.util.ArrayList<double[]> sActs = new java.util.ArrayList<>();
                    for (JsonElement el : st.getAsJsonArray("actions")) {
                        JsonArray row = el.getAsJsonArray();
                        double[] a = new double[row.size()];
                        for (int j = 0; j < row.size(); j++) a[j] = row.get(j).getAsDouble();
                        sActs.add(a);
                    }
                    java.util.ArrayList<Double> sOffs = new java.util.ArrayList<>();
                    for (JsonElement el : st.getAsJsonArray("offsets")) sOffs.add(el.getAsDouble());
                    java.util.ArrayList<Integer> sTs = new java.util.ArrayList<>();
                    for (JsonElement el : st.getAsJsonArray("target_seats")) sTs.add(el.getAsInt());
                    java.util.ArrayList<Integer> sTe = new java.util.ArrayList<>();
                    for (JsonElement el : st.getAsJsonArray("target_entities")) sTe.add(el.getAsInt());
                    OnnxV5Net.PointerResult pr = net.scorePointerStep(enc, curAr, sActs, sOffs, sTs, sTe);
                    stepLogits.add(pr.logits);
                    int pick = st.get("chosen").getAsInt();
                    curAr = pr.nextArCtx[pick];
                }
                double[] finalAr = new double[curAr.length];
                for (int i = 0; i < curAr.length; i++) finalAr[i] = curAr[i];
                out.put("ar_step_logits", stepLogits);
                out.put("final_ar_ctx", finalAr);
            }
            System.out.println(gson.toJson(out));
        } else {
            double[] state = vec(inp, "state");
            double[] hs = net.encodeStateV1(state);
            double value = net.valueFromEncodedV1(hs);
            double[] logits = net.scoreActionsEncodedV1(hs, actions, offsets);
            double[] probs = softmax(logits);
            System.out.println(gson.toJson(Map.of("value", value, "logits", logits, "probs", probs)));
        }
    }
}
