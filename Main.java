import java.io.FileWriter;
import java.io.IOException;
import java.io.PrintWriter;
import java.util.Locale;
import java.util.Random;

public class Main {
    public static void main(String[] args) throws IOException {
        Locale.setDefault(Locale.US);   // punto decimal

        // "Entorno": usuarios concurrentes vs. % de CPU
        Random rnd = new Random(42);
        int n = 60;
        double[] usuarios = new double[n];
        double[] cpu = new double[n];
        for (int i = 0; i < n; i++) {
            double u = i * 100.0 / (n - 1);
            usuarios[i] = u;
            cpu[i] = 5 + 0.8 * u - 0.02 * u * u + 0.0002 * u * u * u + rnd.nextGaussian() * 3;
        }

        AgenteRegresionPolinomial agente = new AgenteRegresionPolinomial(6);
        agente.ajustar(usuarios, cpu);
        agente.resumen();

        System.out.println("\nPredicciones fuera de muestra:");
        for (double u : new double[] { 105, 120 })
            System.out.printf("  %.0f usuarios -> %.2f%% CPU%n", u, agente.actuar(u));

        // Guardar datos y curvas de grado 1, 2, 3 y el elegido
        AgenteRegresionPolinomial g1 = new AgenteRegresionPolinomial(6).ajustar(usuarios, cpu, 1);
        AgenteRegresionPolinomial g2 = new AgenteRegresionPolinomial(6).ajustar(usuarios, cpu, 2);
        AgenteRegresionPolinomial g3 = new AgenteRegresionPolinomial(6).ajustar(usuarios, cpu, 3);
        try (PrintWriter pw = new PrintWriter(new FileWriter("resultados.csv"))) {
            pw.println("usuarios,cpu_real,grado1,grado2,grado3,elegido");
            for (int i = 0; i < n; i++) {
                double u = usuarios[i];
                pw.printf("%.4f,%.4f,%.4f,%.4f,%.4f,%.4f%n",
                        u, cpu[i], g1.actuar(u), g2.actuar(u), g3.actuar(u), agente.actuar(u));
            }
        }
        System.out.println("\nSe guardó resultados.csv");
    }
}
