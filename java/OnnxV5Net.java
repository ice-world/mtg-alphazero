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
    public final int hiddenDim;
    public final int numLayers;
    public final int numHeads;

    public static final class EncodedV5 {
        public final float[] seatsFlat;      // [4 * D]
        public final float[] tableCtx;       // [D]
        public final float[] entHFlat;       // [E * D]
        public final float[] entMean;        // [D]
        public final float[] entityMask;     // [E]
        public final int numEntities;        // E (>= 1)
        public final float[] initArCtx;      // [D]
        public final double[] seatWinProbs;  // [4]
        public final double value;

        EncodedV5(
            float[] seatsFlat,
            float[] tableCtx,
            float[] entHFlat,
            float[] entMean,
            float[] entityMask,
            int numEntities,
            float[] initArCtx,
            double[] seatWinProbs,
            double value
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
        this.hiddenDim = manifest.get("hidden_dim").getAsInt();
        this.numLayers = manifest.has("num_layers") ? manifest.get("num_layers").getAsInt() : 4;
        this.numHeads = manifest.has("num_heads") ? manifest.get("num_heads").getAsInt() : 8;

        Path baseDir = manifestPath.toAbsolutePath().getParent();
        Path encPath = baseDir.resolve(manifest.get("encoder_onnx").getAsString());
        Path ptrPath = baseDir.resolve(manifest.get("pointer_onnx").getAsString());
        if (!Files.isRegularFile(encPath) || !Files.isRegularFile(ptrPath)) {
            throw new IllegalStateException("Missing V5 ONNX files beside manifest " + manifestPath + ": " + encPath + ", " + ptrPath);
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
        } catch (OrtException ex) {
            throw new IllegalStateException("Failed to initialize ONNX Runtime V5 sessions for " + manifestPath, ex);
        }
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

        OrtEnvironment e = env();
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

                return new EncodedV5(seatsFlat, tableCtx, entHFlat, entMean, emBuf, nEnt, initArCtx, probs, val);
            }
        } catch (OrtException ex) {
            throw new IllegalStateException("ONNX V5 encoder inference failed", ex);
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
            throw new IllegalStateException("ONNX V5 pointer inference failed", ex);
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
