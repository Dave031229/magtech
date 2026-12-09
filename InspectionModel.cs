
using System;
using System.Collections.Generic;
using System.Text;

namespace Image_detection
{
    internal sealed class TrainSample
    {
        public string ClassName;
        public bool IsGood;
        public float[] Raw;
        public float[] Gray;
    }

    internal sealed class ClassResult
    {
        public double PGood;                 // 0..1 learned probability of GOOD
        public double Ratio;                 // distance to nearest GOOD / normal GOOD spread
        public double DefectPct;             // % of pixels that differ from the average GOOD picture
        public bool[] DefectMask;            // N*N
        public string BestNgLabel;           // most likely NG type (null if none taught)
        public double BestNgProb;
        public double BestNgRatio;           // distance to that NG type / its normal spread
        public Dictionary<string, double> Probabilities = new Dictionary<string, double>();
    }

    /// <summary>
    /// Learns from taught images.
    ///  - Class-balanced nearest-example classifier (mean distance of the 3 closest examples per class),
    ///    so 30 GOOD samples do not drown 4 NG samples.
    ///  - Per-block variance scaling so colour / edges / texture count equally.
    ///  - "Normal spread" (sigma) per class from leave-one-out nearest-neighbour distances.
    ///  - Average GOOD picture + per-pixel spread for a defect map (works even with only GOOD samples).
    /// </summary>
    internal sealed class InspectionModel
    {
        private const int K = 3;
        private const float StdFloor = 8f;

        private readonly List<string> _names = new List<string>();
        private readonly List<bool> _isGood = new List<bool>();
        private float[][] _vec = new float[0][];
        private int[] _cls = new int[0];
        private int[] _count = new int[0];
        private float[] _mult = new float[0];
        private double[] _sigma = new double[0];
        private float[] _goodMean;
        private float[] _goodStd;
        private int _goodIndex = -1;

        public bool IsReady { get { return _goodIndex >= 0; } }
        public int SampleCount { get { return _cls.Length; } }
        public int GoodCount { get { return _goodIndex >= 0 ? _count[_goodIndex] : 0; } }

        public int NgCount
        {
            get
            {
                int t = 0;
                for (int c = 0; c < _names.Count; c++)
                    if (!_isGood[c]) t += _count[c];
                return t;
            }
        }

        public int ClassCount { get { return _names.Count; } }
        public string ClassName(int c) { return _names[c]; }
        public bool ClassIsGood(int c) { return _isGood[c]; }
        public int ClassSamples(int c) { return _count[c]; }

        // ------------------------------------------------------------------ training

        public void Train(List<TrainSample> samples)
        {
            _names.Clear();
            _isGood.Clear();
            _goodIndex = -1;
            _goodMean = null;
            _goodStd = null;
            int n = samples.Count;
            _vec = new float[n][];
            _cls = new int[n];
            if (n == 0)
            {
                _count = new int[0];
                _sigma = new double[0];
                _mult = new float[0];
                return;
            }

            // classes: GOOD first, then each NG label
            Dictionary<string, int> map = new Dictionary<string, int>();
            bool anyGood = false;
            for (int i = 0; i < n; i++)
            {
                if (samples[i].IsGood) { anyGood = true; break; }
            }
            if (anyGood)
            {
                map["G|"] = 0;
                _names.Add(DatasetStore.GoodName);
                _isGood.Add(true);
                _goodIndex = 0;
            }
            for (int i = 0; i < n; i++)
            {
                TrainSample s = samples[i];
                string key = s.IsGood ? "G|" : ("N|" + s.ClassName);
                int ci;
                if (!map.TryGetValue(key, out ci))
                {
                    ci = _names.Count;
                    map[key] = ci;
                    _names.Add(s.ClassName);
                    _isGood.Add(false);
                }
                _cls[i] = ci;
            }
            int nc = _names.Count;
            _count = new int[nc];
            for (int i = 0; i < n; i++) _count[_cls[i]]++;

            // per-block scaling so every feature group has a comparable influence
            int D = FeatureExtractor.TotalDim;
            double[] mean = new double[D];
            for (int i = 0; i < n; i++)
                for (int d = 0; d < D; d++)
                    mean[d] += samples[i].Raw[d];
            for (int d = 0; d < D; d++) mean[d] /= n;
            double[] vr = new double[D];
            for (int i = 0; i < n; i++)
            {
                for (int d = 0; d < D; d++)
                {
                    double t = samples[i].Raw[d] - mean[d];
                    vr[d] += t * t;
                }
            }
            for (int d = 0; d < D; d++) vr[d] /= n;

            _mult = new float[D];
            int off = 0;
            for (int b = 0; b < FeatureExtractor.BlockSizes.Length; b++)
            {
                int size = FeatureExtractor.BlockSizes[b];
                double sum = 0;
                for (int d = off; d < off + size; d++) sum += vr[d];
                double sd = Math.Sqrt(sum / size);
                double scale = Math.Max(sd, FeatureExtractor.BlockFloors[b]);
                float m = (float)(Math.Sqrt(FeatureExtractor.BlockWeights[b]) / (scale * Math.Sqrt(size)));
                for (int d = off; d < off + size; d++) _mult[d] = m;
                off += size;
            }
            for (int i = 0; i < n; i++)
            {
                float[] v = new float[D];
                for (int d = 0; d < D; d++) v[d] = samples[i].Raw[d] * _mult[d];
                _vec[i] = v;
            }

            // normal spread (sigma) per class
            double wsum = 0;
            for (int b = 0; b < FeatureExtractor.BlockWeights.Length; b++) wsum += FeatureExtractor.BlockWeights[b];
            double unit = Math.Sqrt(wsum);
            double fallback = 0.45 * unit;
            double floor = 0.30 * unit;
            double[] sigSum = new double[nc];
            int[] sigCnt = new int[nc];
            for (int i = 0; i < n; i++)
            {
                int c = _cls[i];
                if (_count[c] < 2) continue;
                double best = double.MaxValue;
                for (int j = 0; j < n; j++)
                {
                    if (j == i || _cls[j] != c) continue;
                    double dd = Dist(_vec[i], _vec[j]);
                    if (dd < best) best = dd;
                }
                sigSum[c] += best;
                sigCnt[c]++;
            }
            double gsum = 0;
            int gcnt = 0;
            for (int c = 0; c < nc; c++)
            {
                if (sigCnt[c] > 0) { gsum += sigSum[c] / sigCnt[c]; gcnt++; }
            }
            double glob = gcnt > 0 ? gsum / gcnt : fallback;
            _sigma = new double[nc];
            for (int c = 0; c < nc; c++)
            {
                double s = sigCnt[c] > 0 ? sigSum[c] / sigCnt[c] : glob;
                _sigma[c] = Math.Max(s, floor);
            }

            // average GOOD picture and its per-pixel spread
            if (anyGood)
            {
                int px = FeatureExtractor.N * FeatureExtractor.N;
                _goodMean = new float[px];
                _goodStd = new float[px];
                int g = 0;
                for (int i = 0; i < n; i++)
                {
                    if (!samples[i].IsGood) continue;
                    g++;
                    for (int p = 0; p < px; p++) _goodMean[p] += samples[i].Gray[p];
                }
                for (int p = 0; p < px; p++) _goodMean[p] /= g;
                double[] acc = new double[px];
                for (int i = 0; i < n; i++)
                {
                    if (!samples[i].IsGood) continue;
                    for (int p = 0; p < px; p++)
                    {
                        double t = samples[i].Gray[p] - _goodMean[p];
                        acc[p] += t * t;
                    }
                }
                float floorStd = g < 3 ? 12f : StdFloor;
                for (int p = 0; p < px; p++)
                {
                    float sd = (float)Math.Sqrt(acc[p] / g);
                    _goodStd[p] = Math.Max(sd, floorStd);
                }
            }
        }

        // ------------------------------------------------------------------ classification

        /// <param name="tol">tolerance multiplier on the normal spread (bigger = more forgiving)</param>
        /// <param name="zThr">pixel is "different" if it deviates more than zThr * spread from the average GOOD picture</param>
        public ClassResult Classify(FeatureSet fs, double tol, double zThr)
        {
            ClassResult res = new ClassResult();
            int nc = _names.Count;
            int n = _vec.Length;
            int D = _mult.Length;

            float[] q = new float[D];
            for (int d = 0; d < D; d++) q[d] = fs.Vector[d] * _mult[d];
            double[] dist = new double[n];
            for (int i = 0; i < n; i++) dist[i] = Dist(q, _vec[i]);

            double[] dNear = new double[nc];
            double[] dK = new double[nc];
            ClassDistances(dist, -1, dNear, dK);
            double[] p = Posterior(dK);

            res.PGood = p[_goodIndex];
            res.Ratio = dNear[_goodIndex] / (_sigma[_goodIndex] * tol);

            int bestNg = -1;
            double bp = -1.0;
            for (int c = 0; c < nc; c++)
            {
                res.Probabilities[_names[c]] = p[c];
                if (_isGood[c]) continue;
                if (p[c] > bp) { bp = p[c]; bestNg = c; }
            }
            if (bestNg >= 0)
            {
                res.BestNgLabel = _names[bestNg];
                res.BestNgProb = bp;
                res.BestNgRatio = dNear[bestNg] / (_sigma[bestNg] * tol);
            }
            else
            {
                res.BestNgLabel = null;
                res.BestNgProb = 0.0;
                res.BestNgRatio = double.PositiveInfinity;
            }

            double pct;
            res.DefectMask = DefectMap(fs.Gray, zThr, out pct);
            res.DefectPct = pct;
            return res;
        }

        private bool[] DefectMap(float[] gray, double zThr, out double pct)
        {
            int N = FeatureExtractor.N;
            bool[] mask = new bool[N * N];
            pct = 0.0;
            if (_goodMean == null) return mask;

            // small alignment search (+-2 px) so a slightly shifted unit is not reported as a defect
            int bestDx = 0, bestDy = 0;
            double bestCost = double.MaxValue;
            for (int dy = -2; dy <= 2; dy++)
            {
                for (int dx = -2; dx <= 2; dx++)
                {
                    double s = 0.0;
                    int cnt = 0;
                    for (int y = 0; y < N; y++)
                    {
                        int yy = y + dy;
                        if (yy < 0 || yy >= N) continue;
                        for (int x = 0; x < N; x++)
                        {
                            int xx = x + dx;
                            if (xx < 0 || xx >= N) continue;
                            s += Math.Abs(gray[y * N + x] - _goodMean[yy * N + xx]);
                            cnt++;
                        }
                    }
                    double cost = cnt > 0 ? s / cnt : double.MaxValue;
                    if (cost < bestCost) { bestCost = cost; bestDx = dx; bestDy = dy; }
                }
            }

            int flagged = 0;
            for (int y = 0; y < N; y++)
            {
                int yy = y + bestDy;
                if (yy < 0 || yy >= N) continue;
                for (int x = 0; x < N; x++)
                {
                    int xx = x + bestDx;
                    if (xx < 0 || xx >= N) continue;
                    double diff = Math.Abs(gray[y * N + x] - _goodMean[yy * N + xx]);
                    if (diff > zThr * _goodStd[yy * N + xx])
                    {
                        mask[y * N + x] = true;
                        flagged++;
                    }
                }
            }
            pct = 100.0 * flagged / (N * N);
            return mask;
        }

        // ------------------------------------------------------------------ self test

        /// <summary>Leave-one-out test: each sample is classified using all the others.</summary>
        public string EvaluateLeaveOneOut()
        {
            int n = _vec.Length;
            if (n < 4) return "Self-test skipped: teach at least 4 samples.";
            if (n > 1500) return "Self-test skipped: more than 1500 samples.";
            int nc = _names.Count;

            float[][] dm = new float[n][];
            for (int i = 0; i < n; i++) dm[i] = new float[n];
            for (int i = 0; i < n; i++)
            {
                for (int j = i + 1; j < n; j++)
                {
                    float d = (float)Dist(_vec[i], _vec[j]);
                    dm[i][j] = d;
                    dm[j][i] = d;
                }
            }

            int[] total = new int[nc];
            int[] correct = new int[nc];
            int binTotal = 0, binCorrect = 0;
            double[] dist = new double[n];
            double[] dNear = new double[nc];
            double[] dK = new double[nc];
            for (int i = 0; i < n; i++)
            {
                int c = _cls[i];
                if (_count[c] < 2) continue;
                for (int j = 0; j < n; j++) dist[j] = dm[i][j];
                ClassDistances(dist, i, dNear, dK);
                double[] p = Posterior(dK);
                int pred = ArgMax(p);
                total[c]++;
                if (pred == c) correct[c]++;
                binTotal++;
                if (_isGood[pred] == _isGood[c]) binCorrect++;
            }

            StringBuilder sb = new StringBuilder();
            if (binTotal == 0) return "Self-test skipped: every class needs at least 2 samples.";
            sb.AppendLine("Self-test (leave-one-out), GOOD vs NG correct: " + (100.0 * binCorrect / binTotal).ToString("0.0") + " %  (" + binCorrect + "/" + binTotal + ")");
            for (int c = 0; c < nc; c++)
            {
                if (total[c] == 0)
                {
                    sb.AppendLine("  " + _names[c] + ": only " + _count[c] + " sample - cannot be tested yet");
                    continue;
                }
                sb.AppendLine("  " + _names[c] + ": " + correct[c] + "/" + total[c] + " recognised as the right type");
            }
            sb.AppendLine("Note: frames captured in a burst of the same unit look alike, so this number is optimistic.");
            sb.AppendLine("Teach different units / small position changes for a more honest result.");
            return sb.ToString();
        }

        // ------------------------------------------------------------------ helpers

        private static double Dist(float[] a, float[] b)
        {
            double s = 0.0;
            for (int d = 0; d < a.Length; d++)
            {
                double t = a[d] - b[d];
                s += t * t;
            }
            return Math.Sqrt(s);
        }

        private void ClassDistances(double[] dist, int exclude, double[] dNear, double[] dK)
        {
            int nc = _names.Count;
            double[][] best = new double[nc][];
            for (int c = 0; c < nc; c++)
            {
                dNear[c] = double.PositiveInfinity;
                best[c] = new double[K];
                for (int j = 0; j < K; j++) best[c][j] = double.PositiveInfinity;
            }
            for (int i = 0; i < _cls.Length; i++)
            {
                if (i == exclude) continue;
                int c = _cls[i];
                double d = dist[i];
                if (d < dNear[c]) dNear[c] = d;
                double[] t = best[c];
                if (d < t[K - 1])
                {
                    int j = K - 1;
                    while (j > 0 && t[j - 1] > d)
                    {
                        t[j] = t[j - 1];
                        j--;
                    }
                    t[j] = d;
                }
            }
            for (int c = 0; c < nc; c++)
            {
                double sum = 0.0;
                int cnt = 0;
                for (int j = 0; j < K; j++)
                {
                    if (!double.IsInfinity(best[c][j]))
                    {
                        sum += best[c][j];
                        cnt++;
                    }
                }
                dK[c] = cnt > 0 ? sum / cnt : double.PositiveInfinity;
            }
        }

        private static double[] Posterior(double[] dK)
        {
            double[] p = new double[dK.Length];
            double tot = 0.0;
            for (int c = 0; c < dK.Length; c++)
            {
                if (double.IsInfinity(dK[c])) continue;
                double s = 1.0 / (dK[c] * dK[c] + 1e-9);
                p[c] = s;
                tot += s;
            }
            if (tot > 0.0)
            {
                for (int c = 0; c < p.Length; c++) p[c] /= tot;
            }
            return p;
        }

        private static int ArgMax(double[] p)
        {
            int best = 0;
            for (int i = 1; i < p.Length; i++)
            {
                if (p[i] > p[best]) best = i;
            }
            return best;
        }
    }
}
