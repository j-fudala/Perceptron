import java.io.BufferedReader;
import java.io.FileReader;
import java.util.*;

public class Project2 {

    static class Perceptron {
        double[] W;
        double bias;
        double alfa;

        Perceptron(int size, double alfa) {
            this.W = new double[size];
            this.bias = 0.0;
            this.alfa = alfa;

            for (int i = 0; i < size; i++) {
                W[i] = Math.random() - 0.5;
            }
        }

        public int classify(double[] x) {
            double NET = -bias;
            for (int k = 0; k < x.length; k++) {
                NET += W[k] * x[k];
            }
            return NET < 0 ? 0 : 1;
        }

        public void learn(double[] x, int y) {
            int pred = classify(x);
            int error = y - pred;

            bias -= alfa * error;

            for (int k = 0; k < W.length; k++) {
                W[k] += alfa * error * x[k];
            }
        }
    }

    static class Data {
        double[] x;
        String label;

        Data(double[] x, String label) {
            this.x = x;
            this.label = label;
        }
    }

    static List<Data> loadData(String fileName) throws Exception {
        List<Data> data = new ArrayList<>();
        BufferedReader br = new BufferedReader(new FileReader(fileName));

        String line = br.readLine();

        while ((line = br.readLine()) != null) {
            String[] parts = line.split(",");

            double[] x = new double[4];
            for (int i = 0; i < 4; i++) {
                x[i] = Double.parseDouble(parts[i]);
            }

            data.add(new Data(x, parts[4]));
        }

        br.close();
        return data;
    }

    static int labelToInt(String label) {
        return label.equals("Iris-setosa") ? 1 : 0;
    }

    static void train(Perceptron p, List<Data> train, int epochs) {
        for (int e = 0; e < epochs; e++) {
            Collections.shuffle(train); 

            for (Data d : train) {
                int y = labelToInt(d.label);
                p.learn(d.x, y);
            }
        }
    }

    static double accuracy(Perceptron p, List<Data> test) {
        int correct = 0;

        for (Data d : test) {
            int pred = p.classify(d.x);
            int y = labelToInt(d.label);

            if (pred == y) correct++;
        }

        return 100.0 * correct / test.size();
    }

    public static void main(String[] args) throws Exception {
        List<Data> data = loadData("iris.txt");

        Collections.shuffle(data, new Random());

        int size = data.size();
        int part = size / 3;

        List<Data> part1 = new ArrayList<>(data.subList(0, part));
        List<Data> part2 = new ArrayList<>(data.subList(part, 2 * part));
        List<Data> part3 = new ArrayList<>(data.subList(2 * part, size));

        List<Data> train = new ArrayList<>();
        train.addAll(part1);
        train.addAll(part2);

        List<Data> test = new ArrayList<>(part3);
        Perceptron p = new Perceptron(4, 0.1);

        train(p, train, 100);

        double acc = accuracy(p, test);
        System.out.println("Accuracy: " + acc + "%");

        Scanner sc = new Scanner(System.in);

        while (true) {
            System.out.println("\nPodaj 4 cechy (lub exit):");
            String line = sc.nextLine();

            if (line.equalsIgnoreCase("exit")) break;

            String[] partsInput = line.trim().split("\\s+");

            if (partsInput.length != 4) {
                System.out.println("Podaj dokładnie 4 liczby");
                continue;
            }

            double[] x = new double[4];

            try {
                for (int i = 0; i < 4; i++) {
                    x[i] = Double.parseDouble(partsInput[i]);
                }
            } catch (Exception e) {
                System.out.println("Błędne dane");
                continue;
            }

            int result = p.classify(x);
            System.out.println("Klasa: " + (result == 1 ? "Iris-setosa" : "Inne"));
        }

        sc.close();
    }
}