package forge.ai.anvil;

import com.google.gson.Gson;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;
import java.util.concurrent.ConcurrentHashMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Exact Java mirror of src/mtg_alphazero/text_encoder.py:
 * - V4 16-dim universal TF-IDF + SVD-16 (`oracle_text_svd16.json`, format = mtg_oracle_svd16_v1)
 * - V5 32-dim Hybrid Dense Lookup (`oracle_text_dense32_int8.bin`, MTGD32V1) + Ridge-aligned
 *   TF-IDF SVD-32 fallback (`oracle_text_svd32.json`, format = mtg_oracle_svd32_v1)
 * Evaluates identically to Python (< 1e-5 diff) with proper card names masked to `~`.
 */
public final class OracleTextEncoder {
    public static final int TEXT_EMB_DIM = 16;
    public static final int V5_TEXT_EMB_DIM = 32;

    private static final Pattern MANA_PAT = Pattern.compile("\\{([^}]+)\\}");
    private static final Pattern PAREN_PAT = Pattern.compile("\\([^)]*\\)");
    private static final Pattern TOKEN_PAT = Pattern.compile("[a-z0-9_~]+");
    private static final Set<String> STOPWORDS = Set.of(
        "a", "an", "the", "of", "to", "and", "or", "in", "on", "at", "by", "for",
        "with", "as", "is", "are", "be", "this", "that", "it", "its", "if", "then",
        "from", "into", "their", "your", "you", "may", "can", "have", "has", "was"
    );

    // V4 16-dim state
    private static volatile Map<String, double[]> weights = null;
    private static volatile boolean loadAttempted = false;
    private static final Map<String, double[]> CACHE = new ConcurrentHashMap<>();

    // V5 32-dim hybrid state (optional dense int8 binary table + SVD-32 fallback + Ridge align)
    private static volatile Map<String, double[]> weightsV5 = null;
    private static volatile long[] denseHashesV5 = null;
    private static volatile byte[] denseVecsV5 = null; // flattened [nRows * V5_TEXT_EMB_DIM]
    private static volatile double[][] ridgeAlignV5 = null;
    private static volatile boolean loadAttemptedV5 = false;
    private static final Map<String, double[]> CACHE_V5 = new ConcurrentHashMap<>();

    private OracleTextEncoder() {}

    public static long fnv1a64Signed(String text) {
        long h = 0xcbf29ce484222325L;
        byte[] bytes = text.getBytes(StandardCharsets.UTF_8);
        for (byte b : bytes) {
            h ^= (b & 0xFFL);
            h *= 0x100000001b3L;
        }
        return h;
    }

    private static Map<String, double[]> loadSvdWeights(Path path, int expectedDim) throws IOException {
        String text = Files.readString(path);
        JsonObject root = JsonParser.parseString(text).getAsJsonObject();
        JsonObject wObj = root.getAsJsonObject("weights");
        Map<String, double[]> map = new HashMap<>(wObj.size() * 2);
        for (Map.Entry<String, JsonElement> e : wObj.entrySet()) {
            JsonArray arr = e.getValue().getAsJsonArray();
            double[] v = new double[expectedDim];
            int lim = Math.min(expectedDim, arr.size());
            for (int i = 0; i < lim; i++) v[i] = arr.get(i).getAsDouble();
            map.put(e.getKey(), v);
        }
        return map;
    }

    public static void loadFromPath(Path path) {
        if (path == null || !Files.isRegularFile(path)) return;
        try {
            weights = loadSvdWeights(path, TEXT_EMB_DIM);
            loadAttempted = true;
            CACHE.clear();
        } catch (IOException ignored) {
            loadAttempted = true;
        }
    }

    public static void loadV5FromPaths(Path svd32Path, Path densePath) {
        synchronized (OracleTextEncoder.class) {
            weightsV5 = null;
            denseHashesV5 = null;
            denseVecsV5 = null;
            ridgeAlignV5 = null;
            CACHE_V5.clear();
            if (svd32Path != null && Files.isRegularFile(svd32Path)) {
                try {
                    weightsV5 = loadSvdWeights(svd32Path, V5_TEXT_EMB_DIM);
                } catch (IOException ignored) {
                }
            }
            if (densePath != null && Files.isRegularFile(densePath)) {
                try (DataInputStream in = new DataInputStream(new BufferedInputStream(Files.newInputStream(densePath)))) {
                    byte[] magic = new byte[8];
                    in.readFully(magic);
                    if ("MTGD32V1".equals(new String(magic, StandardCharsets.US_ASCII))) {
                        int dim = in.readInt();
                        int nRows = in.readInt();
                        int hasRidge = in.readInt();
                        if (dim == V5_TEXT_EMB_DIM && nRows >= 0) {
                            if (hasRidge != 0) {
                                double[][] ridge = new double[dim][dim];
                                for (int r = 0; r < dim; r++) {
                                    for (int c = 0; c < dim; c++) {
                                        ridge[r][c] = in.readFloat();
                                    }
                                }
                                ridgeAlignV5 = ridge;
                            }
                            long[] hashes = new long[nRows];
                            byte[] vecs = new byte[nRows * dim];
                            for (int i = 0; i < nRows; i++) {
                                hashes[i] = in.readLong();
                                in.readFully(vecs, i * dim, dim);
                            }
                            denseHashesV5 = hashes;
                            denseVecsV5 = vecs;
                        }
                    }
                } catch (IOException ignored) {
                }
            }
            loadAttemptedV5 = true;
        }
    }

    private static Map<String, double[]> ensureLoaded() {
        if (!loadAttempted) {
            synchronized (OracleTextEncoder.class) {
                if (!loadAttempted) {
                    String prop = System.getProperty("az.textEncoder", "");
                    if (!prop.isBlank()) {
                        loadFromPath(Path.of(prop));
                    } else {
                        Path[] fallbacks = new Path[] {
                            Path.of("checkpoints/oracle_text_svd16.json"),
                            Path.of("../checkpoints/oracle_text_svd16.json"),
                            Path.of("../../checkpoints/oracle_text_svd16.json")
                        };
                        for (Path p : fallbacks) {
                            if (Files.isRegularFile(p)) {
                                loadFromPath(p);
                                break;
                            }
                        }
                    }
                    loadAttempted = true;
                }
            }
        }
        return weights;
    }

    private static void ensureLoadedV5() {
        if (loadAttemptedV5) return;
        synchronized (OracleTextEncoder.class) {
            if (loadAttemptedV5) return;
            Path svdP = null;
            String svdProp = System.getProperty("az.textEncoderV5", "");
            if (!svdProp.isBlank() && Files.isRegularFile(Path.of(svdProp))) {
                svdP = Path.of(svdProp);
            } else {
                for (Path cand : new Path[] {
                    Path.of("checkpoints/oracle_text_svd32.json"),
                    Path.of("../checkpoints/oracle_text_svd32.json"),
                    Path.of("../../checkpoints/oracle_text_svd32.json")
                }) {
                    if (Files.isRegularFile(cand)) {
                        svdP = cand;
                        break;
                    }
                }
            }
            Path denseP = null;
            String denseProp = System.getProperty("az.denseTextEncoderV5", "");
            if (!denseProp.isBlank() && Files.isRegularFile(Path.of(denseProp))) {
                denseP = Path.of(denseProp);
            } else {
                for (Path cand : new Path[] {
                    Path.of("checkpoints/oracle_text_dense32_int8.bin"),
                    Path.of("../checkpoints/oracle_text_dense32_int8.bin"),
                    Path.of("../../checkpoints/oracle_text_dense32_int8.bin")
                }) {
                    if (Files.isRegularFile(cand)) {
                        denseP = cand;
                        break;
                    }
                }
            }
            loadV5FromPaths(svdP, denseP);
        }
    }

    public static String normalizeOracleText(String cardName, String typeLine, String oracleText) {
        String text = oracleText == null ? "" : oracleText.replace("\\n", " ").replace('\n', ' ').replace('\r', ' ');
        text = PAREN_PAT.matcher(text).replaceAll(" ");
        if (cardName != null && !cardName.isEmpty()) {
            text = Pattern.compile(Pattern.quote(cardName), Pattern.CASE_INSENSITIVE).matcher(text).replaceAll(" ~ ");
            int comma = cardName.indexOf(',');
            if (comma >= 0) {
                String nick = cardName.substring(0, comma).trim();
                if (nick.length() >= 3) {
                    text = Pattern.compile("\\b" + Pattern.quote(nick) + "\\b", Pattern.CASE_INSENSITIVE)
                        .matcher(text)
                        .replaceAll(" ~ ");
                }
            }
        }
        Matcher m = MANA_PAT.matcher(text);
        StringBuffer sb = new StringBuffer();
        while (m.find()) {
            String raw = m.group(1).trim().toUpperCase(Locale.ROOT);
            String rep;
            if ("T".equals(raw)) {
                rep = " sym_tap ";
            } else if ("Q".equals(raw)) {
                rep = " sym_untap ";
            } else if ("X".equals(raw)) {
                rep = " mana_x ";
            } else if ("W".equals(raw) || "U".equals(raw) || "B".equals(raw) || "R".equals(raw) || "G".equals(raw) || "C".equals(raw)) {
                rep = " mana_" + raw.toLowerCase(Locale.ROOT) + " ";
            } else if (!raw.isEmpty() && raw.chars().allMatch(Character::isDigit)) {
                rep = " mana_num ";
            } else {
                rep = " mana_hybrid ";
            }
            m.appendReplacement(sb, rep);
        }
        m.appendTail(sb);
        return ((typeLine == null ? "" : typeLine) + " " + sb).toLowerCase(Locale.ROOT);
    }

    private static double[] encodeSvd(String norm, Map<String, double[]> wMap, int dim) {
        double[] vec = new double[dim];
        if (wMap == null || wMap.isEmpty()) return vec;
        List<String> unigrams = new ArrayList<>();
        Matcher tm = TOKEN_PAT.matcher(norm);
        while (tm.find()) {
            String tok = tm.group();
            if (!tok.isEmpty() && !STOPWORDS.contains(tok)) {
                unigrams.add(tok);
            }
        }
        if (unigrams.isEmpty()) return vec;
        Map<String, Integer> counts = new HashMap<>();
        for (String t : unigrams) counts.merge(t, 1, Integer::sum);
        for (int i = 0; i < unigrams.size() - 1; i++) {
            counts.merge(unigrams.get(i) + "_" + unigrams.get(i + 1), 1, Integer::sum);
        }
        for (Map.Entry<String, Integer> e : counts.entrySet()) {
            double[] w = wMap.get(e.getKey());
            if (w == null) continue;
            double tf = 1.0 + Math.log((double) e.getValue());
            for (int d = 0; d < dim; d++) {
                vec[d] += tf * w[d];
            }
        }
        normalizeInPlace(vec);
        return vec;
    }

    private static void normalizeInPlace(double[] vec) {
        double normSq = 0.0;
        for (double v : vec) normSq += v * v;
        double normV = Math.sqrt(normSq);
        if (normV > 1e-8) {
            for (int d = 0; d < vec.length; d++) vec[d] /= normV;
        }
    }

    public static double[] encode(String cardName, String typeLine, String oracleText) {
        Map<String, double[]> wMap = ensureLoaded();
        if (wMap == null || wMap.isEmpty()) {
            return new double[TEXT_EMB_DIM];
        }
        String cacheKey = (cardName == null ? "" : cardName) + "|" + (typeLine == null ? "" : typeLine) + "|" + (oracleText == null ? "" : oracleText);
        double[] cached = CACHE.get(cacheKey);
        if (cached != null) return cached;
        double[] vec = encodeSvd(normalizeOracleText(cardName, typeLine, oracleText), wMap, TEXT_EMB_DIM);
        CACHE.put(cacheKey, vec);
        return vec;
    }

    public static double[] encodeV5(String cardName, String typeLine, String oracleText) {
        ensureLoadedV5();
        String cacheKey = (cardName == null ? "" : cardName) + "|" + (typeLine == null ? "" : typeLine) + "|" + (oracleText == null ? "" : oracleText);
        double[] cached = CACHE_V5.get(cacheKey);
        if (cached != null) return cached;

        String norm = normalizeOracleText(cardName, typeLine, oracleText);
        String trimmed = norm.trim();
        long[] hashes = denseHashesV5;
        byte[] vecs = denseVecsV5;
        if (hashes != null && vecs != null && !trimmed.isEmpty()) {
            long h = fnv1a64Signed(trimmed);
            int idx = Arrays.binarySearch(hashes, h);
            if (idx >= 0) {
                double[] out = new double[V5_TEXT_EMB_DIM];
                int base = idx * V5_TEXT_EMB_DIM;
                for (int d = 0; d < V5_TEXT_EMB_DIM; d++) {
                    out[d] = vecs[base + d] / 127.0;
                }
                normalizeInPlace(out);
                CACHE_V5.put(cacheKey, out);
                return out;
            }
        }

        double[] base = encodeSvd(norm, weightsV5, V5_TEXT_EMB_DIM);
        double[][] ridge = ridgeAlignV5;
        if (ridge != null && ridge.length == V5_TEXT_EMB_DIM) {
            double[] aligned = new double[V5_TEXT_EMB_DIM];
            for (int r = 0; r < V5_TEXT_EMB_DIM; r++) {
                double s = 0.0;
                double[] row = ridge[r];
                for (int c = 0; c < V5_TEXT_EMB_DIM; c++) s += row[c] * base[c];
                aligned[r] = s;
            }
            normalizeInPlace(aligned);
            CACHE_V5.put(cacheKey, aligned);
            return aligned;
        }
        CACHE_V5.put(cacheKey, base);
        return base;
    }

    /** Standalone CLI parity check:
     *  V4: OracleTextEncoder <svd16.json> <name> <types> <oracle>
     *  V5: OracleTextEncoder --v5 <svd32.json|none> <dense.bin|none> <name> <types> <oracle>
     */
    public static void main(String[] args) {
        if (args.length >= 6 && "--v5".equals(args[0])) {
            Path svdP = "none".equals(args[1]) ? null : Path.of(args[1]);
            Path denseP = "none".equals(args[2]) ? null : Path.of(args[2]);
            loadV5FromPaths(svdP, denseP);
            double[] emb = encodeV5(args[3], args[4], args[5]);
            System.out.println(new Gson().toJson(emb));
            return;
        }
        if (args.length < 4) {
            System.err.println("Usage: OracleTextEncoder <svd.json> <name> <types> <oracle>");
            System.exit(2);
        }
        loadFromPath(Path.of(args[0]));
        double[] emb = encode(args[1], args[2], args[3]);
        System.out.println(new Gson().toJson(emb));
    }
}
