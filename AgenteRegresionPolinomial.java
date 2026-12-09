import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

/**
 * Agente de Regresión Polinomial
 * Simulación basada en computadora
 *
 * Implementa la solución por Mínimos Cuadrados vista en clase:
 *
 *     y = Xβ + e
 *     E(β) = (y - Xβ)ᵀ (y - Xβ)
 *     ∂E/∂β = 0  ->  XᵀX β = Xᵀy  ->  β = (XᵀX)⁻¹ Xᵀ y
 *
 * La matriz de diseño X tiene columnas [1, x, x², ..., xⁿ].
 *
 * Ciclo del agente:  PERCIBIR -> RAZONAR -> ACTUAR
 *   percibir(x, y) : recibe las observaciones
 *   razonar()      : ajusta grados 1..gradoMax y elige el mejor (validación cruzada)
 *   actuar(x)      : predice con el modelo elegido
 */
public class AgenteRegresionPolinomial {

    
    public static class Modelo {
        public int grado;
        public double[] beta;
        public double sse;
        public double r2;
        public double r2Ajustado;
        public double cvRmse;
    }

    private final int gradoMax;
    private final int kFolds;
    private final double tolerancia;
    private final Random rng;

    private double[] x;
    private double[] y;
    private double mu = 0.0;      // evita XᵀX mal condicionada
    private double sigma = 1.0;

    private int grado = -1;
    private double[] beta;
    private final Map<Integer, Modelo> reporte = new LinkedHashMap<>();

    public AgenteRegresionPolinomial(int gradoMax, int kFolds, double tolerancia, long semilla) {
        this.gradoMax = gradoMax;
        this.kFolds = kFolds;
        this.tolerancia = tolerancia;
        this.rng = new Random(semilla);
    }

    public AgenteRegresionPolinomial(int gradoMax) {
        this(gradoMax, 5, 0.10, 0L);
    }

    // algebra basica

    private static double[][] transpuesta(double[][] a) {
        double[][] t = new double[a[0].length][a.length];
        for (int i = 0; i < a.length; i++)
            for (int j = 0; j < a[0].length; j++)
                t[j][i] = a[i][j];
        return t;
    }

    private static double[][] multiplicar(double[][] a, double[][] b) {
        int n = a.length, m = b[0].length, p = b.length;
        double[][] c = new double[n][m];
        for (int i = 0; i < n; i++)
            for (int k = 0; k < p; k++)
                for (int j = 0; j < m; j++)
                    c[i][j] += a[i][k] * b[k][j];
        return c;
    }

    private static double[] multiplicar(double[][] a, double[] v) {
        double[] r = new double[a.length];
        for (int i = 0; i < a.length; i++)
            for (int j = 0; j < v.length; j++)
                r[i] += a[i][j] * v[j];
        return r;
    }

    // gaus-jordan
    private static double[][] inversa(double[][] a) {
        int n = a.length;
        double[][] aug = new double[n][2 * n];
        for (int i = 0; i < n; i++) {
            System.arraycopy(a[i], 0, aug[i], 0, n);
            aug[i][n + i] = 1.0;
        }
        for (int col = 0; col < n; col++) {
            int piv = col;
            for (int r = col + 1; r < n; r++)
                if (Math.abs(aug[r][col]) > Math.abs(aug[piv][col])) piv = r;
            if (Math.abs(aug[piv][col]) < 1e-12)
                throw new ArithmeticException("XᵀX es singular (no invertible)");
            double[] tmp = aug[col]; aug[col] = aug[piv]; aug[piv] = tmp;

            double d = aug[col][col];
            for (int j = 0; j < 2 * n; j++) aug[col][j] /= d;
            for (int r = 0; r < n; r++) {
                if (r == col) continue;
                double f = aug[r][col];
                if (f == 0) continue;
                for (int j = 0; j < 2 * n; j++) aug[r][j] -= f * aug[col][j];
            }
        }
        double[][] inv = new double[n][n];
        for (int i = 0; i < n; i++) System.arraycopy(aug[i], n, inv[i], 0, n);
        return inv;
    }

    // regresion
    private double[][] matrizDiseno(double[] xs, int g) {
        double[][] m = new double[xs.length][g + 1];
        for (int i = 0; i < xs.length; i++) {
            double z = (xs[i] - mu) / sigma;
            double p = 1.0;
            for (int j = 0; j <= g; j++) {
                m[i][j] = p;
                p *= z;
            }
        }
        return m;
    }

    /** β = (XᵀX)⁻¹ Xᵀ y */
    private static double[] ecuacionNormal(double[][] X, double[] y) {
        double[][] Xt = transpuesta(X);
        double[][] inv = inversa(multiplicar(Xt, X));
        double[] Xty = multiplicar(Xt, y);
        return multiplicar(inv, Xty);
    }

    private static double sse(double[] y, double[] yHat) {
        double s = 0;
        for (int i = 0; i < y.length; i++) {
            double e = y[i] - yHat[i];
            s += e * e;                    
        }
        return s;
    }

    private static double r2(double[] y, double[] yHat) {
        double media = 0;
        for (double v : y) media += v;
        media /= y.length;
        double ssTot = 0;
        for (double v : y) ssTot += (v - media) * (v - media);
        return ssTot > 0 ? 1 - sse(y, yHat) / ssTot : 1.0;
    }

    private double cvRmse(int g) {
        int n = x.length;
        int k = Math.min(kFolds, n);
        List<Integer> idx = new ArrayList<>();
        for (int i = 0; i < n; i++) idx.add(i);
        java.util.Collections.shuffle(idx, rng);

        double sumaMse = 0;
        for (int f = 0; f < k; f++) {
            List<Integer> test = new ArrayList<>(), train = new ArrayList<>();
            for (int i = 0; i < n; i++) (i % k == f ? test : train).add(idx.get(i));
            if (train.size() <= g) return Double.POSITIVE_INFINITY;

            double[] xtr = new double[train.size()], ytr = new double[train.size()];
            for (int i = 0; i < train.size(); i++) { xtr[i] = x[train.get(i)]; ytr[i] = y[train.get(i)]; }
            double[] b = ecuacionNormal(matrizDiseno(xtr, g), ytr);

            double[] xte = new double[test.size()];
            for (int i = 0; i < test.size(); i++) xte[i] = x[test.get(i)];
            double[] pred = multiplicar(matrizDiseno(xte, g), b);

            double mse = 0;
            for (int i = 0; i < test.size(); i++) {
                double e = y[test.get(i)] - pred[i];
                mse += e * e;
            }
            sumaMse += mse / test.size();
        }
        return Math.sqrt(sumaMse / k);
    }

    // ciclo agente
    public AgenteRegresionPolinomial percibir(double[] x, double[] y) {
        if (x.length != y.length)
            throw new IllegalArgumentException("x e y deben tener la misma longitud");
        this.x = x.clone();
        this.y = y.clone();

        double m = 0;
        for (double v : x) m += v;
        m /= x.length;
        double var = 0;
        for (double v : x) var += (v - m) * (v - m);
        this.mu = m;
        this.sigma = Math.sqrt(var / x.length) > 0 ? Math.sqrt(var / x.length) : 1.0;
        return this;
    }

    // Ajusta grados 1..gradoMax y elige el más simple con error CV cercano al mejor.
    public AgenteRegresionPolinomial razonar() {
        return razonar(-1);
    }

    // Si gradoForzado > 0, se usa ese grado.
    public AgenteRegresionPolinomial razonar(int gradoForzado) {
        if (x == null) throw new IllegalStateException("Primero llama a percibir(x, y)");
        int n = x.length;
        reporte.clear();

        for (int g = 1; g <= gradoMax; g++) {
            if (n <= g + 1) break;
            double[][] X = matrizDiseno(x, g);
            double[] b = ecuacionNormal(X, y);
            double[] yHat = multiplicar(X, b);

            Modelo m = new Modelo();
            m.grado = g;
            m.beta = b;
            m.sse = sse(y, yHat);
            m.r2 = r2(y, yHat);
            m.r2Ajustado = 1 - (1 - m.r2) * (n - 1.0) / (n - g - 1.0);
            m.cvRmse = cvRmse(g);
            reporte.put(g, m);
        }

        if (gradoForzado > 0) {
            grado = gradoForzado;
        } else {
            double mejor = Double.POSITIVE_INFINITY;
            for (Modelo m : reporte.values()) mejor = Math.min(mejor, m.cvRmse);
            grado = -1;
            for (Modelo m : reporte.values()) {            
                if (m.cvRmse <= mejor * (1 + tolerancia)) { grado = m.grado; break; }
            }
        }
        beta = reporte.get(grado).beta;
        return this;
    }

    public double[] actuar(double[] xNuevo) {
        if (beta == null) throw new IllegalStateException("Primero llama a razonar()");
        return multiplicar(matrizDiseno(xNuevo, grado), beta);
    }

    public double actuar(double xNuevo) {
        return actuar(new double[] { xNuevo })[0];
    }

    public AgenteRegresionPolinomial ajustar(double[] x, double[] y) {
        return percibir(x, y).razonar();
    }

    public AgenteRegresionPolinomial ajustar(double[] x, double[] y, int gradoForzado) {
        return percibir(x, y).razonar(gradoForzado);
    }

    // utilidades
    public int getGrado() { return grado; }
    public Map<Integer, Modelo> getReporte() { return reporte; }

    /** Convierte β (sobre z = (x-mu)/sigma) a coeficientes en la x original. */
    public double[] coeficientesOriginales() {
        double a = 1.0 / sigma, c = -mu / sigma;           // z = a·x + c
        double[] res = { 0.0 };                             // polinomio acumulado
        // Horner: res = res * (a x + c) + b_i, de mayor a menor grado
        for (int i = beta.length - 1; i >= 0; i--) {
            double[] nuevo = new double[res.length + 1];
            for (int j = 0; j < res.length; j++) {
                nuevo[j] += res[j] * c;
                nuevo[j + 1] += res[j] * a;
            }
            nuevo[0] += beta[i];
            res = nuevo;
        }
        // quitar ceros sobrantes al final
        int len = res.length;
        while (len > 1 && Math.abs(res[len - 1]) < 1e-15) len--;
        return java.util.Arrays.copyOf(res, len);
    }

    public String ecuacion() {
        double[] c = coeficientesOriginales();
        StringBuilder sb = new StringBuilder("y = ");
        for (int i = 0; i < c.length; i++) {
            if (i == 0) sb.append(String.format("%.4g", c[i]));
            else if (i == 1) sb.append(String.format(" %+.4gx", c[i]));
            else sb.append(String.format(" %+.4gx^%d", c[i], i));
        }
        return sb.toString();
    }

    public void resumen() {
        System.out.printf("%5s %9s %9s %12s %10s%n", "Grado", "R2", "R2 adj", "SSE", "CV-RMSE");
        for (Modelo m : reporte.values()) {
            String marca = m.grado == grado ? "  <-- elegido" : "";
            System.out.printf("%5d %9.4f %9.4f %12.4f %10.4f%s%n",
                    m.grado, m.r2, m.r2Ajustado, m.sse, m.cvRmse, marca);
        }
        System.out.println("\nModelo final: " + ecuacion());
    }
}
