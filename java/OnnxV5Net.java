package forge.ai.anvil;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import com.google.gson.JsonObject;
import java.nio.FloatBuffer;
import java.nio.LongBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * In-JVM C++ ONNX Runtime backend for V5 AlphaZero Entity Transformer + AlphaStar Autoregressive Pointer.
 *
 * Uses a two-graph ONNX split for maximum throughput in MCTS & autoregressive decoding:
 * 1. `*_encoder.onnx` (4-layer Entity Transformer): evaluated ONCE per decision state -> cached `EncodedV5`.
 * 2. `*_pointer.onnx` (Autoregressive Pointer Step): evaluated per step in <0.15ms -> `(logits, nextArCtx)`.
 *
 * Numerically matches PyTorch `AlphaZeroV5TransformerNet` to < 1e-5 max abs diff.
 */
public final class OnnxV5Net implements AutoCloseable {
    private static volatile OrtEnvironment ENV = null;

    private final OrtSession encoderSession;
    private final OrtSession pointerSession;
    public final int globalDim;
    public final int oppSlots;
    public final int oppDim;
    public final int entityDim;
    public final int actionDim;
    public final int beliefDim;
    public final int deckDim;
    public final int handSemDim;
    public final int deckBeliefDim;
    public final boolean hasSelfDeckInput;
    public final int hiddenDim;
    public final int numLayers;
    public final int numHeads;

    private static final int ENC_CACHE_CAP = Integer.getInteger("az.onnx.encCacheCap", 16);

    private static final class CachedEnc {
        final long hash;
        final float[] gBuf, oBuf, aBuf, dBuf, eBuf;
        final int nEnt;
        final EncodedV5 encoded;

        CachedEnc(long hash, float[] gBuf, float[] oBuf, float[] aBuf, float[] dBuf, float[] eBuf, int nEnt, EncodedV5 encoded) {
            this.hash = hash;
            this.gBuf = gBuf;
            this.oBuf = oBuf;
            this.aBuf = aBuf;
            this.dBuf = dBuf;
            this.eBuf = eBuf;
            this.nEnt = nEnt;
            this.encoded = encoded;
        }

        boolean matches(long h, float[] g, float[] o, float[] a, float[] d, float[] e, int ne) {
            return this.hash == h && this.nEnt == ne
                && java.util.Arrays.equals(this.gBuf, g)
                && java.util.Arrays.equals(this.oBuf, o)
                && java.util.Arrays.equals(this.aBuf, a)
                && java.util.Arrays.equals(this.dBuf, d)
                && java.util.Arrays.equals(this.eBuf, e);
        }
    }

    private final ThreadLocal<java.util.ArrayDeque<CachedEnc>> encCache =
        ThreadLocal.withInitial(() -> new java.util.ArrayDeque<>(Math.max(4, ENC_CACHE_CAP)));

    public static final class EncodedV5 {
        public final float[] seatsFlat;          // [4 * D]
        public final float[] tableCtx;           // [D]
        public final float[] entHFlat;           // [E * D]
        public final float[] entMean;            // [D]
        public final float[] entityMask;         // [E]
        public final int numEntities;            // E (>= 1)
        public final float[] initArCtx;          // [D]
        public final double[] seatWinProbs;      // [4]
        public final double value;
        public final double[][] oppBeliefProbs;  // [oppSlots][beliefDim] (zero-padded if legacy 7-output ONNX)
        public final double[][] oppDeckBelief;   // [oppSlots][deckBeliefDim] (empty if V5/V8)
        public final double[][] oppHandSem;      // [oppSlots][handSemDim] (empty if V5/V8)

        EncodedV5(
            float[] seatsFlat,
            float[] tableCtx,
            float[] entHFlat,
            float[] entMean,
            float[] entityMask,
            int numEntities,
            float[] initArCtx,
            double[] seatWinProbs,
            double value,
            double[][] oppBeliefProbs,
            double[][] oppDeckBelief,
            double[][] oppHandSem
        ) {
            this.seatsFlat = seatsFlat;
            this.tableCtx = tableCtx;
            this.entHFlat = entHFlat;
            this.entMean = entMean;
            this.entityMask = entityMask;
            this.numEntities = numEntities;
            this.initArCtx = initArCtx;
            this.seatWinProbs = seatWinProbs;
            this.value = value;
            this.oppBeliefProbs = oppBeliefProbs;
            this.oppDeckBelief = oppDeckBelief;
            this.oppHandSem = oppHandSem;
        }
    }

    public static final class PointerResult {
        public final double[] logits;        // [A]
        public final float[][] nextArCtx;    // [A][D]

        PointerResult(double[] logits, float[][] nextArCtx) {
            this.logits = logits;
            this.nextArCtx = nextArCtx;
        }
    }

    private static OrtEnvironment env() {
        if (ENV == null) {
            synchronized (OnnxV5Net.class) {
                if (ENV == null) {
                    ENV = OrtEnvironment.getEnvironment();
                }
            }
        }
        return ENV;
    }

    public OnnxV5Net(Path manifestPath, JsonObject manifest) {
        this.globalDim = manifest.get("global_dim").getAsInt();
        this.oppSlots = manifest.get("opp_slots").getAsInt();
        this.oppDim = manifest.get("opp_dim").getAsInt();
        this.entityDim = manifest.get("entity_dim").getAsInt();
        this.actionDim = manifest.get("action_dim").getAsInt();
        this.beliefDim = manifest.has("belief_dim") ? manifest.get("belief_dim").getAsInt() : 3;
        this.deckDim = manifest.has("deck_dim") ? manifest.get("deck_dim").getAsInt() : 0;
        this.handSemDim = manifest.has("hand_sem_dim") ? manifest.get("hand_sem_dim").getAsInt() : 0;
        this.deckBeliefDim = manifest.has("deck_belief_dim") ? manifest.get("deck_belief_dim").getAsInt() : 0;
        this.hiddenDim = manifest.get("hidden_dim").getAsInt();
        this.numLayers = manifest.has("num_layers") ? manifest.get("num_layers").getAsInt() : 4;
        this.numHeads = manifest.has("num_heads") ? manifest.get("num_heads").getAsInt() : 8;

        Path baseDir = manifestPath.toAbsolutePath().getParent();
        Path encPath = baseDir.resolve(manifest.get("encoder_onnx").getAsString());
        Path ptrPath = baseDir.resolve(manifest.get("pointer_onnx").getAsString());
        if (!Files.isRegularFile(encPath) || !Files.isRegularFile(ptrPath)) {
            throw new IllegalStateException("Missing V5/V9 ONNX files beside manifest " + manifestPath + ": " + encPath + ", " + ptrPath);
        }

        try (OrtSession.SessionOptions opts = new OrtSession.SessionOptions()) {
            int intra = Integer.getInteger("az.onnx.intraThreads", 1);
            opts.setIntraOpNumThreads(Math.max(1, intra));
            opts.setInterOpNumThreads(1);
            opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
            if (Boolean.parseBoolean(System.getProperty("az.onnx.cuda", "false"))) {
                try {
                    opts.addCUDA(Integer.getInteger("az.onnx.cudaDevice", 0));
                } catch (OrtException ignored) {
                    // Graceful fallback to CPU SIMD ExecutionProvider
                }
            }
            OrtEnvironment e = env();
            this.encoderSession = e.createSession(encPath.toString(), opts);
            this.pointerSession = e.createSession(ptrPath.toString(), opts);
            this.hasSelfDeckInput = this.deckDim > 0 && this.encoderSession.getInputNames().contains("self_deck");
        } catch (OrtException ex) {
            throw new IllegalStateException("Failed to initialize ONNX Runtime V5/V9 sessions for " + manifestPath, ex);
        }
    }

    public boolean isV9() {
        return hasSelfDeckInput || deckDim > 0 || deckBeliefDim > 0 || handSemDim > 0;
    }

    private static long hashBuffers(float[] g, float[] o, float[] a, float[] d, float[] e, int nEnt) {
        long h = 0x9E3779B97F4A7C15L ^ nEnt;
        for (float v : g) h = (h ^ Float.floatToRawIntBits(v)) * 0xBF58476D1CE4E5B9L;
        for (float v : o) h = (h ^ Float.floatToRawIntBits(v)) * 0x94D049BB133111EBL;
        for (float v : a) h = (h ^ Float.floatToRawIntBits(v)) * 0xBF58476D1CE4E5B9L;
        if (d != null) {
            for (float v : d) h = (h ^ Float.floatToRawIntBits(v)) * 0x94D049BB133111EBL;
        }
        int stride = Math.max(1, e.length / 64);
        for (int i = 0; i < e.length; i += stride) {
            h = (h ^ Float.floatToRawIntBits(e[i])) * 0x94D049BB133111EBL;
        }
        return h ^ (h >>> 31);
    }

    private static double[][] unpack2D(float[] flat, int rows, int cols) {
        double[][] out = new double[rows][cols];
        if (flat == null || rows <= 0 || cols <= 0) return out;
        int flatCols = flat.length >= rows * cols ? cols : Math.max(1, flat.length / Math.max(1, rows));
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < Math.min(cols, flatCols); c++) {
                int idx = r * flatCols + c;
                if (idx < flat.length) out[r][c] = flat[idx];
            }
        }
        return out;
    }

    public EncodedV5 encode(EdhFeatures.Observation obs) {
        float[] gBuf = new float[globalDim];
        if (obs.globalState != null) {
            int lim = Math.min(globalDim, obs.globalState.length);
            for (int i = 0; i < lim; i++) gBuf[i] = (float) obs.globalState[i];
        }

        float[] oBuf = new float[oppSlots * oppDim];
        if (obs.opponents != null) {
            for (int s = 0; s < Math.min(oppSlots, obs.opponents.length); s++) {
                double[] row = obs.opponents[s];
                if (row == null) continue;
                int lim = Math.min(oppDim, row.length);
                int off = s * oppDim;
                for (int j = 0; j < lim; j++) oBuf[off + j] = (float) row[j];
            }
        }

        float[] aliveBuf = new float[4];
        if (obs.seatAlive != null) {
            for (int i = 0; i < Math.min(4, obs.seatAlive.length); i++) aliveBuf[i] = (float) obs.seatAlive[i];
        } else {
            for (int i = 0; i < 4; i++) aliveBuf[i] = 1.0f;
        }

        float[] dBuf = hasSelfDeckInput ? new float[deckDim] : null;
        if (dBuf != null && obs.selfDeck != null) {
            int lim = Math.min(deckDim, obs.selfDeck.length);
            for (int i = 0; i < lim; i++) dBuf[i] = (float) obs.selfDeck[i];
        }

        int rawEnt = obs.entities != null ? obs.entities.length : 0;
        int nEnt = Math.max(1, rawEnt);
        float[] eBuf = new float[nEnt * entityDim];
        float[] emBuf = new float[nEnt];
        if (rawEnt > 0) {
            for (int i = 0; i < rawEnt; i++) {
                double[] row = obs.entities[i];
                emBuf[i] = 1.0f;
                if (row == null) continue;
                int lim = Math.min(entityDim, row.length);
                int off = i * entityDim;
                for (int j = 0; j < lim; j++) eBuf[off + j] = (float) row[j];
            }
        }

        long h = 0L;
        java.util.ArrayDeque<CachedEnc> cache = null;
        if (ENC_CACHE_CAP > 0) {
            h = hashBuffers(gBuf, oBuf, aliveBuf, dBuf, eBuf, nEnt);
            cache = encCache.get();
            for (CachedEnc ce : cache) {
                if (ce.matches(h, gBuf, oBuf, aliveBuf, dBuf, eBuf, nEnt)) {
                    return ce.encoded;
                }
            }
        }

        OrtEnvironment e = env();
        OnnxTensor tD = null;
        try (
            OnnxTensor tG = OnnxTensor.createTensor(e, FloatBuffer.wrap(gBuf), new long[] {1, globalDim});
            OnnxTensor tO = OnnxTensor.createTensor(e, FloatBuffer.wrap(oBuf), new long[] {1, oppSlots, oppDim});
            OnnxTensor tA = OnnxTensor.createTensor(e, FloatBuffer.wrap(aliveBuf), new long[] {1, 4});
            OnnxTensor tE = OnnxTensor.createTensor(e, FloatBuffer.wrap(eBuf), new long[] {1, nEnt, entityDim});
            OnnxTensor tM = OnnxTensor.createTensor(e, FloatBuffer.wrap(emBuf), new long[] {1, nEnt})
        ) {
            Map<String, OnnxTensor> inputs = new HashMap<>(8);
            inputs.put("global_state", tG);
            inputs.put("opponents", tO);
            inputs.put("seat_alive", tA);
            if (hasSelfDeckInput) {
                tD = OnnxTensor.createTensor(e, FloatBuffer.wrap(dBuf), new long[] {1, deckDim});
                inputs.put("self_deck", tD);
            }
            inputs.put("entities", tE);
            inputs.put("entity_mask", tM);

            try (OrtSession.Result res = encoderSession.run(inputs)) {
                float[] seatsFlat = flattenFloatTensor((OnnxTensor) res.get(0));
                float[] tableCtx = flattenFloatTensor((OnnxTensor) res.get(1));
                float[] entHFlat = flattenFloatTensor((OnnxTensor) res.get(2));
                float[] entMean = flattenFloatTensor((OnnxTensor) res.get(3));
                float[] initArCtx = flattenFloatTensor((OnnxTensor) res.get(4));
                float[] probsF = flattenFloatTensor((OnnxTensor) res.get(5));
                float[] valF = flattenFloatTensor((OnnxTensor) res.get(6));

                double[] probs = new double[4];
                for (int i = 0; i < Math.min(4, probsF.length); i++) probs[i] = probsF[i];
                double val = valF.length > 0 ? valF[0] : 0.0;

                double[][] beliefProbs = res.size() >= 8
                    ? unpack2D(flattenFloatTensor((OnnxTensor) res.get(7)), oppSlots, beliefDim)
                    : new double[oppSlots][beliefDim];
                double[][] deckBelief = (res.size() >= 9 && deckBeliefDim > 0)
                    ? unpack2D(flattenFloatTensor((OnnxTensor) res.get(8)), oppSlots, deckBeliefDim)
                    : new double[oppSlots][deckBeliefDim];
                double[][] handSem = (res.size() >= 10 && handSemDim > 0)
                    ? unpack2D(flattenFloatTensor((OnnxTensor) res.get(9)), oppSlots, handSemDim)
                    : new double[oppSlots][handSemDim];

                EncodedV5 out = new EncodedV5(
                    seatsFlat, tableCtx, entHFlat, entMean, emBuf, nEnt, initArCtx, probs, val,
                    beliefProbs, deckBelief, handSem
                );
                if (cache != null) {
                    if (cache.size() >= ENC_CACHE_CAP) cache.removeFirst();
                    cache.addLast(new CachedEnc(h, gBuf, oBuf, aliveBuf, dBuf, eBuf, nEnt, out));
                }
                return out;
            }
        } catch (OrtException ex) {
            throw new IllegalStateException("ONNX V5/V9 encoder inference failed", ex);
        } finally {
            if (tD != null) tD.close();
        }
    }

    /** V8/V9 Batched ONNX encoder evaluation (B >= 1): pads entities to maxE for high SIMD throughput in MCTS leaf batches. */
    public EncodedV5[] encodeBatch(List<EdhFeatures.Observation> batch) {
        int bsz = batch != null ? batch.size() : 0;
        if (bsz <= 0) return new EncodedV5[0];
        if (bsz == 1) return new EncodedV5[] {encode(batch.get(0))};

        int maxE = 1;
        for (EdhFeatures.Observation obs : batch) {
            if (obs != null && obs.entities != null && obs.entities.length > maxE) {
                maxE = obs.entities.length;
            }
        }

        float[] gBuf = new float[bsz * globalDim];
        float[] oBuf = new float[bsz * oppSlots * oppDim];
        float[] aBuf = new float[bsz * 4];
        float[] dBuf = hasSelfDeckInput ? new float[bsz * deckDim] : null;
        float[] eBuf = new float[bsz * maxE * entityDim];
        float[] emBuf = new float[bsz * maxE];

        for (int b = 0; b < bsz; b++) {
            EdhFeatures.Observation obs = batch.get(b);
            if (obs == null) {
                for (int i = 0; i < 4; i++) aBuf[b * 4 + i] = 1.0f;
                continue;
            }
            if (obs.globalState != null) {
                int lim = Math.min(globalDim, obs.globalState.length);
                int off = b * globalDim;
                for (int i = 0; i < lim; i++) gBuf[off + i] = (float) obs.globalState[i];
            }
            if (obs.opponents != null) {
                int bOff = b * oppSlots * oppDim;
                for (int s = 0; s < Math.min(oppSlots, obs.opponents.length); s++) {
                    double[] row = obs.opponents[s];
                    if (row == null) continue;
                    int lim = Math.min(oppDim, row.length);
                    int off = bOff + s * oppDim;
                    for (int j = 0; j < lim; j++) oBuf[off + j] = (float) row[j];
                }
            }
            if (obs.seatAlive != null) {
                for (int i = 0; i < Math.min(4, obs.seatAlive.length); i++) aBuf[b * 4 + i] = (float) obs.seatAlive[i];
            } else {
                for (int i = 0; i < 4; i++) aBuf[b * 4 + i] = 1.0f;
            }
            if (dBuf != null && obs.selfDeck != null) {
                int lim = Math.min(deckDim, obs.selfDeck.length);
                int off = b * deckDim;
                for (int i = 0; i < lim; i++) dBuf[off + i] = (float) obs.selfDeck[i];
            }
            if (obs.entities != null && obs.entities.length > 0) {
                int eBase = b * maxE * entityDim;
                int mBase = b * maxE;
                for (int i = 0; i < obs.entities.length; i++) {
                    emBuf[mBase + i] = 1.0f;
                    double[] row = obs.entities[i];
                    if (row == null) continue;
                    int lim = Math.min(entityDim, row.length);
                    int off = eBase + i * entityDim;
                    for (int j = 0; j < lim; j++) eBuf[off + j] = (float) row[j];
                }
            }
        }

        OrtEnvironment e = env();
        OnnxTensor tD = null;
        try (
            OnnxTensor tG = OnnxTensor.createTensor(e, FloatBuffer.wrap(gBuf), new long[] {bsz, globalDim});
            OnnxTensor tO = OnnxTensor.createTensor(e, FloatBuffer.wrap(oBuf), new long[] {bsz, oppSlots, oppDim});
            OnnxTensor tA = OnnxTensor.createTensor(e, FloatBuffer.wrap(aBuf), new long[] {bsz, 4});
            OnnxTensor tE = OnnxTensor.createTensor(e, FloatBuffer.wrap(eBuf), new long[] {bsz, maxE, entityDim});
            OnnxTensor tM = OnnxTensor.createTensor(e, FloatBuffer.wrap(emBuf), new long[] {bsz, maxE})
        ) {
            Map<String, OnnxTensor> inputs = new HashMap<>(8);
            inputs.put("global_state", tG);
            inputs.put("opponents", tO);
            inputs.put("seat_alive", tA);
            if (hasSelfDeckInput) {
                tD = OnnxTensor.createTensor(e, FloatBuffer.wrap(dBuf), new long[] {bsz, deckDim});
                inputs.put("self_deck", tD);
            }
            inputs.put("entities", tE);
            inputs.put("entity_mask", tM);

            try (OrtSession.Result res = encoderSession.run(inputs)) {
                float[] seatsAll = flattenFloatTensor((OnnxTensor) res.get(0));
                float[] tableAll = flattenFloatTensor((OnnxTensor) res.get(1));
                float[] entHAll = flattenFloatTensor((OnnxTensor) res.get(2));
                float[] entMAll = flattenFloatTensor((OnnxTensor) res.get(3));
                float[] initArAll = flattenFloatTensor((OnnxTensor) res.get(4));
                float[] probsAll = flattenFloatTensor((OnnxTensor) res.get(5));
                float[] valAll = flattenFloatTensor((OnnxTensor) res.get(6));
                float[] belAll = res.size() >= 8 ? flattenFloatTensor((OnnxTensor) res.get(7)) : null;
                float[] dbAll = (res.size() >= 9 && deckBeliefDim > 0) ? flattenFloatTensor((OnnxTensor) res.get(8)) : null;
                float[] hsAll = (res.size() >= 10 && handSemDim > 0) ? flattenFloatTensor((OnnxTensor) res.get(9)) : null;

                EncodedV5[] outs = new EncodedV5[bsz];
                int seatsStride = 4 * hiddenDim;
                int entStride = maxE * hiddenDim;
                int belStride = oppSlots * beliefDim;
                int dbStride = oppSlots * deckBeliefDim;
                int hsStride = oppSlots * handSemDim;
                for (int b = 0; b < bsz; b++) {
                    float[] seatsFlat = new float[seatsStride];
                    System.arraycopy(seatsAll, b * seatsStride, seatsFlat, 0, seatsStride);
                    float[] tableCtx = new float[hiddenDim];
                    System.arraycopy(tableAll, b * hiddenDim, tableCtx, 0, hiddenDim);
                    float[] entHFlat = new float[entStride];
                    System.arraycopy(entHAll, b * entStride, entHFlat, 0, entStride);
                    float[] entMean = new float[hiddenDim];
                    System.arraycopy(entMAll, b * hiddenDim, entMean, 0, hiddenDim);
                    float[] maskSlice = new float[maxE];
                    System.arraycopy(emBuf, b * maxE, maskSlice, 0, maxE);
                    float[] initAr = new float[hiddenDim];
                    System.arraycopy(initArAll, b * hiddenDim, initAr, 0, hiddenDim);
                    double[] probs = new double[4];
                    for (int i = 0; i < 4; i++) probs[i] = probsAll[b * 4 + i];
                    double val = valAll[b];
                    double[][] beliefProbs = new double[oppSlots][beliefDim];
                    if (belAll != null && belAll.length >= (b + 1) * belStride) {
                        for (int s = 0; s < oppSlots; s++) {
                            for (int k = 0; k < beliefDim; k++) {
                                beliefProbs[s][k] = belAll[b * belStride + s * beliefDim + k];
                            }
                        }
                    }
                    double[][] deckBel = new double[oppSlots][deckBeliefDim];
                    if (dbAll != null && dbAll.length >= (b + 1) * dbStride) {
                        for (int s = 0; s < oppSlots; s++) {
                            for (int k = 0; k < deckBeliefDim; k++) {
                                deckBel[s][k] = dbAll[b * dbStride + s * deckBeliefDim + k];
                            }
                        }
                    }
                    double[][] handSem = new double[oppSlots][handSemDim];
                    if (hsAll != null && hsAll.length >= (b + 1) * hsStride) {
                        for (int s = 0; s < oppSlots; s++) {
                            for (int k = 0; k < handSemDim; k++) {
                                handSem[s][k] = hsAll[b * hsStride + s * handSemDim + k];
                            }
                        }
                    }
                    outs[b] = new EncodedV5(
                        seatsFlat, tableCtx, entHFlat, entMean, maskSlice, maxE, initAr, probs, val,
                        beliefProbs, deckBel, handSem
                    );
                }
                return outs;
            }
        } catch (OrtException ex) {
            throw new IllegalStateException("ONNX V5/V9 batched encoder inference failed", ex);
        } finally {
            if (tD != null) tD.close();
        }
    }

    public PointerResult pointerStep(
        EncodedV5 enc,
        float[] arCtx,
        List<double[]> actions,
        List<Double> offsets,
        List<Integer> targetSeats,
        List<Integer> targetEntities
    ) {
        int nAct = actions != null ? actions.size() : 0;
        if (nAct <= 0) {
            return new PointerResult(new double[0], new float[0][0]);
        }
        float[] useAr = (arCtx != null && arCtx.length == hiddenDim) ? arCtx : enc.initArCtx;

        float[] actBuf = new float[nAct * actionDim];
        float[] offBuf = new float[nAct];
        long[] tsBuf = new long[nAct];
        long[] teBuf = new long[nAct];
        float[] amBuf = new float[nAct];
        for (int i = 0; i < nAct; i++) {
            double[] a = actions.get(i);
            if (a != null) {
                int lim = Math.min(actionDim, a.length);
                int base = i * actionDim;
                for (int k = 0; k < lim; k++) actBuf[base + k] = (float) a[k];
            }
            offBuf[i] = (offsets != null && i < offsets.size() && offsets.get(i) != null) ? offsets.get(i).floatValue() : 0.0f;
            tsBuf[i] = (targetSeats != null && i < targetSeats.size() && targetSeats.get(i) != null) ? targetSeats.get(i) : -1L;
            teBuf[i] = (targetEntities != null && i < targetEntities.size() && targetEntities.get(i) != null) ? targetEntities.get(i) : -1L;
            amBuf[i] = 1.0f;
        }

        OrtEnvironment e = env();
        try (
            OnnxTensor tSeats = OnnxTensor.createTensor(e, FloatBuffer.wrap(enc.seatsFlat), new long[] {1, 4, hiddenDim});
            OnnxTensor tTable = OnnxTensor.createTensor(e, FloatBuffer.wrap(enc.tableCtx), new long[] {1, hiddenDim});
            OnnxTensor tEntH = OnnxTensor.createTensor(e, FloatBuffer.wrap(enc.entHFlat), new long[] {1, enc.numEntities, hiddenDim});
            OnnxTensor tEntM = OnnxTensor.createTensor(e, FloatBuffer.wrap(enc.entMean), new long[] {1, hiddenDim});
            OnnxTensor tEMask = OnnxTensor.createTensor(e, FloatBuffer.wrap(enc.entityMask), new long[] {1, enc.numEntities});
            OnnxTensor tAr = OnnxTensor.createTensor(e, FloatBuffer.wrap(useAr), new long[] {1, hiddenDim});
            OnnxTensor tActs = OnnxTensor.createTensor(e, FloatBuffer.wrap(actBuf), new long[] {1, nAct, actionDim});
            OnnxTensor tOffs = OnnxTensor.createTensor(e, FloatBuffer.wrap(offBuf), new long[] {1, nAct});
            OnnxTensor tTS = OnnxTensor.createTensor(e, LongBuffer.wrap(tsBuf), new long[] {1, nAct});
            OnnxTensor tTE = OnnxTensor.createTensor(e, LongBuffer.wrap(teBuf), new long[] {1, nAct});
            OnnxTensor tAM = OnnxTensor.createTensor(e, FloatBuffer.wrap(amBuf), new long[] {1, nAct})
        ) {
            Map<String, OnnxTensor> inputs = new HashMap<>(16);
            inputs.put("seats", tSeats);
            inputs.put("table_ctx", tTable);
            inputs.put("ent_h", tEntH);
            inputs.put("ent_mean", tEntM);
            inputs.put("entity_mask", tEMask);
            inputs.put("ar_ctx", tAr);
            inputs.put("actions", tActs);
            inputs.put("offsets", tOffs);
            inputs.put("target_seats", tTS);
            inputs.put("target_entities", tTE);
            inputs.put("action_mask", tAM);

            try (OrtSession.Result res = pointerSession.run(inputs)) {
                float[] logitsF = flattenFloatTensor((OnnxTensor) res.get(0));
                float[] nextArFlat = flattenFloatTensor((OnnxTensor) res.get(1));

                double[] logits = new double[nAct];
                for (int i = 0; i < Math.min(nAct, logitsF.length); i++) logits[i] = logitsF[i];

                float[][] nextAr = new float[nAct][hiddenDim];
                for (int i = 0; i < nAct; i++) {
                    System.arraycopy(nextArFlat, i * hiddenDim, nextAr[i], 0, hiddenDim);
                }
                return new PointerResult(logits, nextAr);
            }
        } catch (OrtException ex) {
            throw new IllegalStateException("ONNX V5/V9 pointer inference failed", ex);
        }
    }

    private static float[] flattenFloatTensor(OnnxTensor tensor) {
        FloatBuffer fb = tensor.getFloatBuffer();
        float[] out = new float[fb.remaining()];
        fb.get(out);
        return out;
    }

    @Override
    public void close() {
        try {
            encoderSession.close();
        } catch (OrtException ignored) {
        }
        try {
            pointerSession.close();
        } catch (OrtException ignored) {
        }
    }
}
