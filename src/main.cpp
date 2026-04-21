
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
#include <omp.h>

//matriz cuadrada de tamaño n x n, almacenada en formato fila mayor
struct Matrix {
    int n;
    std::vector<double> a;

    Matrix() : n(0) {}
    explicit Matrix(int n_) : n(n_), a(static_cast<size_t>(n_) * n_, 0.0) {}

    inline double& operator()(int i, int j) { return a[static_cast<size_t>(i) * n + j]; }
    inline double  operator()(int i, int j) const { return a[static_cast<size_t>(i) * n + j]; }
};
// clamp_block asegura que el tamaño de bloque sea positivo y no mayor que n, con un valor por defecto de 64.
static inline int clamp_block(int b, int n) {
    if (b <= 0) return std::min(64, std::max(1, n));
    return std::min(b, std::max(1, n));
}
// genera una matriz n x n con valores aleatorios entre -1.0 y 1.0 usando la semilla dada para reproducibilidad.
// Utiliza el motor de números aleatorios Mersenne Twister (std::mt19937) y una distribución uniforme real (std::uniform_real_distribution).
Matrix random_matrix(int n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    Matrix M(n);
    for (double &x : M.a) x = dist(rng);
    return M;
}
// calcula la máxima diferencia absoluta entre los elementos correspondientes de dos matrices A y B. 
//Si las matrices tienen tamaños diferentes, devuelve infinito.
double max_abs_diff(const Matrix& A, const Matrix& B) {
    if (A.n != B.n) return std::numeric_limits<double>::infinity();
    double ans = 0.0;
    for (size_t i = 0; i < A.a.size(); ++i) ans = std::max(ans, std::abs(A.a[i] - B.a[i]));
    return ans;
}
// llena la matriz C con ceros utilizando std::fill para establecer todos los elementos del vector a en 0.0.
void zero(Matrix& C) {
    std::fill(C.a.begin(), C.a.end(), 0.0);
}
//realiza la suma elemento a elemento de dos matrices A y B, asumiendo que ambas tienen el mismo tamaño.
Matrix add(const Matrix& A, const Matrix& B) {
    Matrix C(A.n);
    for (size_t i = 0; i < A.a.size(); ++i) C.a[i] = A.a[i] + B.a[i];
    return C;
}
//realiza la resta elemento a elemento de dos matrices A y B, asumiendo que ambas tienen el mismo tamaño.
Matrix subm(const Matrix& A, const Matrix& B) {
    Matrix C(A.n);
    for (size_t i = 0; i < A.a.size(); ++i) C.a[i] = A.a[i] - B.a[i];
    return C;
}
//extrae un bloque cuadrado de tamaño sz x sz de la matriz A, comenzando en la posición (r0, c0).
Matrix slice(const Matrix& A, int r0, int c0, int sz) {
    Matrix S(sz);
    for (int i = 0; i < sz; ++i)
        for (int j = 0; j < sz; ++j)
            S(i, j) = A(r0 + i, c0 + j);
    return S;
}
// inserta una matriz S dentro de la matriz A, comenzando en la posición (r0, c0).
// Se asume que S cabe dentro de A a partir de esa posición, es decir, r0 + S.n <= A.n y c0 + S.n <= A.n.
// Este método se utiliza para recombinar las submatrices resultantes de las multiplicaciones recursivas en el algoritmo de Strassen.
void paste(Matrix& A, const Matrix& S, int r0, int c0) {
    for (int i = 0; i < S.n; ++i)
        for (int j = 0; j < S.n; ++j)
            A(r0 + i, c0 + j) = S(i, j);
}
// calcula la siguiente potencia de 2 mayor o igual a n. Esto es útil para el algoritmo de Strassen, 
//que requiere matrices de tamaño potencia de 2.
int next_pow2(int n) {
    int p = 1;
    while (p < n) p <<= 1;
    return p;
}
// rellena una matriz A con ceros hasta el siguiente tamaño de potencia de 2, devolviendo la nueva matriz.
// Si A ya es de tamaño potencia de 2, simplemente devuelve una copia de A.
Matrix pad_to_pow2(const Matrix& A) {
    int p = next_pow2(A.n);
    Matrix P(p);
    for (int i = 0; i < A.n; ++i)
        for (int j = 0; j < A.n; ++j)
            P(i, j) = A(i, j);
    return P;
}
// recorta una matriz A de tamaño potencia de 2 a su tamaño original n x n, devolviendo la nueva matriz.
// Se asume que n <= A.n, es decir, que A fue creada a partir de una matriz original de tamaño n x n y luego rellenada con ceros.
Matrix crop(const Matrix& A, int n) {
    Matrix C(n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            C(i, j) = A(i, j);
    return C;
}
// realiza la multiplicación de matrices clásica entre A y B, devolviendo el resultado en C.
//Complejidad O(n^3) y orden de bucles i-k-j porque así el acceso a B(k,j) y C(i,j) es más amigable con memoria.
Matrix classic_mul(const Matrix& A, const Matrix& B) {
    int n = A.n;
    Matrix C(n);
    // orden i-k-j mejora un poco la localidad respecto a i-j-k
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < n; ++k) {
            double aik = A(i, k);
            for (int j = 0; j < n; ++j) {
                C(i, j) += aik * B(k, j);
            }
        }
    }
    return C;
}
// En vez de trabajar con toda la matriz de una vez, trabaja con pequeños subproblemas.
// Complejidad O(n^3) pero con mejor rendimiento debido a la mejora en la localidad de memoria. 
// El tamaño del bloque se ajusta para no exceder n.
Matrix blocked_mul(const Matrix& A, const Matrix& B, int block) {
    int n = A.n;
    int bs = clamp_block(block, n);
    Matrix C(n);

    for (int ii = 0; ii < n; ii += bs) {
        int iend = std::min(ii + bs, n);
        for (int kk = 0; kk < n; kk += bs) {
            int kend = std::min(kk + bs, n);
            for (int jj = 0; jj < n; jj += bs) {
                int jend = std::min(jj + bs, n);
                for (int i = ii; i < iend; ++i) {
                    for (int k = kk; k < kend; ++k) {
                        double aik = A(i, k);
                        for (int j = jj; j < jend; ++j) {
                            C(i, j) += aik * B(k, j);
                        }
                    }
                }
            }
        }
    }
    return C;
}
// realiza la multiplicación de matrices utilizando un enfoque de bloque (tiled) y 
//paralelizando con OpenMP para mejorar el rendimiento en sistemas con múltiples núcleos.
// Complejidad O(n^3) pero con mejor rendimiento debido a la mejora en la localidad de memoria y el paralelismo.
//collapse(2) permite paralelizar los bucles anidados ii y jj, asignando bloques de la matriz C a diferentes hebras.
//Cada hebra es responsable de calcular un bloque específico de la matriz C, lo que reduce la contención y mejora el rendimiento.
Matrix blocked_mul_omp(const Matrix& A, const Matrix& B, int block, int threads) {
    int n = A.n;
    int bs = clamp_block(block, n);
    Matrix C(n);
    omp_set_num_threads(std::max(1, threads));

    // paralelizamos por bloques (ii,jj). Cada hebra es dueña de su bloque de C.
    #pragma omp parallel for collapse(2) schedule(static)
    for (int ii = 0; ii < n; ii += bs) {
        for (int jj = 0; jj < n; jj += bs) {
            for (int kk = 0; kk < n; kk += bs) {
                int iend = std::min(ii + bs, n);
                int jend = std::min(jj + bs, n);
                int kend = std::min(kk + bs, n);
                for (int i = ii; i < iend; ++i) {
                    for (int k = kk; k < kend; ++k) {
                        double aik = A(i, k);
                        for (int j = jj; j < jend; ++j) {
                            C(i, j) += aik * B(k, j);
                        }
                    }
                }
            }
        }
    }
    return C;
}
// Implementación recursiva del algoritmo de Strassen para multiplicar matrices de tamaño potencia de 2.
// El algoritmo divide cada matriz en 4 submatrices y realiza 7 multiplicaciones recursivas en lugar de 8,
// lo que reduce la complejidad a O(n^log2(7)) ≈ O(n^2.81).
Matrix strassen_seq_pow2(const Matrix& A, const Matrix& B, int cutoff, int base_block) {
    int n = A.n;
    if (n <= cutoff) {
        if (base_block > 1) return blocked_mul(A, B, base_block);
        return classic_mul(A, B);
    }

    int h = n / 2;
    Matrix A11 = slice(A, 0, 0, h);
    Matrix A12 = slice(A, 0, h, h);
    Matrix A21 = slice(A, h, 0, h);
    Matrix A22 = slice(A, h, h, h);

    Matrix B11 = slice(B, 0, 0, h);
    Matrix B12 = slice(B, 0, h, h);
    Matrix B21 = slice(B, h, 0, h);
    Matrix B22 = slice(B, h, h, h);

    Matrix M1 = strassen_seq_pow2(add(A11, A22), add(B11, B22), cutoff, base_block);
    Matrix M2 = strassen_seq_pow2(add(A21, A22), B11, cutoff, base_block);
    Matrix M3 = strassen_seq_pow2(A11, subm(B12, B22), cutoff, base_block);
    Matrix M4 = strassen_seq_pow2(A22, subm(B21, B11), cutoff, base_block);
    Matrix M5 = strassen_seq_pow2(add(A11, A12), B22, cutoff, base_block);
    Matrix M6 = strassen_seq_pow2(subm(A21, A11), add(B11, B12), cutoff, base_block);
    Matrix M7 = strassen_seq_pow2(subm(A12, A22), add(B21, B22), cutoff, base_block);

    Matrix C11 = add(subm(add(M1, M4), M5), M7);
    Matrix C12 = add(M3, M5);
    Matrix C21 = add(M2, M4);
    Matrix C22 = add(subm(add(M1, M3), M2), M6);

    Matrix C(n);
    paste(C, C11, 0, 0);
    paste(C, C12, 0, h);
    paste(C, C21, h, 0);
    paste(C, C22, h, h);
    return C;
}
// función de conveniencia que se encarga de rellenar las matrices A y B a tamaño potencia de 2, llamar a la función recursiva strassen_seq_pow2 y
// luego recortar el resultado a su tamaño original.
Matrix strassen_seq(const Matrix& A, const Matrix& B, int cutoff, int base_block) {
    Matrix Ap = pad_to_pow2(A);
    Matrix Bp = pad_to_pow2(B);
    Matrix Cp = strassen_seq_pow2(Ap, Bp, cutoff, base_block);
    return crop(Cp, A.n);
}
// Implementación recursiva del algoritmo de Strassen con paralelismo utilizando OpenMP.
// El parámetro depth se utiliza para controlar la profundidad de paralelismo, 
// evitando la sobrecarga de crear demasiadas tareas en niveles muy bajos de la recursión. 
// El parámetro max_par_depth define hasta qué profundidad se deben crear tareas paralelas. 
// Si depth es menor que max_par_depth, se crean tareas para cada una de las 7 multiplicaciones recursivas de Strassen.
// De lo contrario, se ejecutan de forma secuencial.
Matrix strassen_omp_pow2(const Matrix& A, const Matrix& B, int cutoff, int base_block, int depth, int max_par_depth) {
    int n = A.n;
    if (n <= cutoff) {
        if (base_block > 1) return blocked_mul(A, B, base_block);
        return classic_mul(A, B);
    }

    int h = n / 2;
    Matrix A11 = slice(A, 0, 0, h);
    Matrix A12 = slice(A, 0, h, h);
    Matrix A21 = slice(A, h, 0, h);
    Matrix A22 = slice(A, h, h, h);

    Matrix B11 = slice(B, 0, 0, h);
    Matrix B12 = slice(B, 0, h, h);
    Matrix B21 = slice(B, h, 0, h);
    Matrix B22 = slice(B, h, h, h);

    Matrix M1, M2, M3, M4, M5, M6, M7;
    bool spawn = depth < max_par_depth;

    if (spawn) {
        #pragma omp task shared(M1)
        M1 = strassen_omp_pow2(add(A11, A22), add(B11, B22), cutoff, base_block, depth + 1, max_par_depth);
        #pragma omp task shared(M2)
        M2 = strassen_omp_pow2(add(A21, A22), B11, cutoff, base_block, depth + 1, max_par_depth);
        #pragma omp task shared(M3)
        M3 = strassen_omp_pow2(A11, subm(B12, B22), cutoff, base_block, depth + 1, max_par_depth);
        #pragma omp task shared(M4)
        M4 = strassen_omp_pow2(A22, subm(B21, B11), cutoff, base_block, depth + 1, max_par_depth);
        #pragma omp task shared(M5)
        M5 = strassen_omp_pow2(add(A11, A12), B22, cutoff, base_block, depth + 1, max_par_depth);
        #pragma omp task shared(M6)
        M6 = strassen_omp_pow2(subm(A21, A11), add(B11, B12), cutoff, base_block, depth + 1, max_par_depth);
        #pragma omp task shared(M7)
        M7 = strassen_omp_pow2(subm(A12, A22), add(B21, B22), cutoff, base_block, depth + 1, max_par_depth);
        #pragma omp taskwait
    } else {
        M1 = strassen_omp_pow2(add(A11, A22), add(B11, B22), cutoff, base_block, depth + 1, max_par_depth);
        M2 = strassen_omp_pow2(add(A21, A22), B11, cutoff, base_block, depth + 1, max_par_depth);
        M3 = strassen_omp_pow2(A11, subm(B12, B22), cutoff, base_block, depth + 1, max_par_depth);
        M4 = strassen_omp_pow2(A22, subm(B21, B11), cutoff, base_block, depth + 1, max_par_depth);
        M5 = strassen_omp_pow2(add(A11, A12), B22, cutoff, base_block, depth + 1, max_par_depth);
        M6 = strassen_omp_pow2(subm(A21, A11), add(B11, B12), cutoff, base_block, depth + 1, max_par_depth);
        M7 = strassen_omp_pow2(subm(A12, A22), add(B21, B22), cutoff, base_block, depth + 1, max_par_depth);
    }

    Matrix C11 = add(subm(add(M1, M4), M5), M7);
    Matrix C12 = add(M3, M5);
    Matrix C21 = add(M2, M4);
    Matrix C22 = add(subm(add(M1, M3), M2), M6);

    Matrix C(n);
    paste(C, C11, 0, 0);
    paste(C, C12, 0, h);
    paste(C, C21, h, 0);
    paste(C, C22, h, h);
    return C;
}
// función de conveniencia que se encarga de rellenar las matrices A y B a tamaño potencia de 2, 
// llamar a la función recursiva strassen_omp_pow2 y
// luego recortar el resultado a su tamaño original.
Matrix strassen_omp(const Matrix& A, const Matrix& B, int cutoff, int base_block, int threads, int max_par_depth) {
    omp_set_num_threads(std::max(1, threads));
    Matrix Ap = pad_to_pow2(A);
    Matrix Bp = pad_to_pow2(B);
    Matrix Cp;
    #pragma omp parallel
    {
        #pragma omp single
        {
            Cp = strassen_omp_pow2(Ap, Bp, cutoff, base_block, 0, max_par_depth);
        }
    }
    return crop(Cp, A.n);
}
// estructura para almacenar la configuración del programa, con valores por defecto para cada opción.
struct Config {
    std::string algo = "classic";
    int n = 512;
    int reps = 3;
    int block = 64;
    int cutoff = 128;
    int threads = 1;
    int max_par_depth = 2;
    unsigned seed = 42;
    bool verify = false;
    std::string csv = "";
};
// función para imprimir el uso del programa, mostrando las opciones disponibles y su formato.
void print_usage(const char* prog) {
    std::cout
        << "Uso: " << prog << " [opciones]\n"
        << "  --algo classic|blocked|strassen|blocked_omp|strassen_omp|hybrid\n"
        << "  --n N\n"
        << "  --reps R\n"
        << "  --block B\n"
        << "  --cutoff C\n"
        << "  --threads P\n"
        << "  --max-par-depth D\n"
        << "  --seed S\n"
        << "  --verify\n"
        << "  --csv archivo.csv\n";
}
// función para parsear los argumentos de la línea de comandos, llenando una estructura Config con los valores correspondientes.
// Si se encuentra una opción desconocida o falta un valor para una opción que lo requiere, se lanza una excepción con un mensaje de error.
Config parse_args(int argc, char** argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        std::string x = argv[i];
        auto need = [&](const std::string& opt) {
            if (i + 1 >= argc) throw std::runtime_error("Falta valor para " + opt);
            return std::string(argv[++i]);
        };
        if (x == "--algo") cfg.algo = need(x);
        else if (x == "--n") cfg.n = std::stoi(need(x));
        else if (x == "--reps") cfg.reps = std::stoi(need(x));
        else if (x == "--block") cfg.block = std::stoi(need(x));
        else if (x == "--cutoff") cfg.cutoff = std::stoi(need(x));
        else if (x == "--threads") cfg.threads = std::stoi(need(x));
        else if (x == "--max-par-depth") cfg.max_par_depth = std::stoi(need(x));
        else if (x == "--seed") cfg.seed = static_cast<unsigned>(std::stoul(need(x)));
        else if (x == "--verify") cfg.verify = true;
        else if (x == "--csv") cfg.csv = need(x);
        else if (x == "--help" || x == "-h") { print_usage(argv[0]); std::exit(0); }
        else throw std::runtime_error("Opción desconocida: " + x);
    }
    return cfg;
}
//  función que ejecuta el algoritmo de multiplicación de matrices seleccionado en la configuración, 
// llamando a la función correspondiente según el valor de cfg.algo. Si el algoritmo no es reconocido, se lanza una excepción con un mensaje de error.
Matrix run_algo(const Config& cfg, const Matrix& A, const Matrix& B) {
    if (cfg.algo == "classic") return classic_mul(A, B);
    if (cfg.algo == "blocked") return blocked_mul(A, B, cfg.block);
    if (cfg.algo == "strassen") return strassen_seq(A, B, cfg.cutoff, 1);
    if (cfg.algo == "blocked_omp") return blocked_mul_omp(A, B, cfg.block, cfg.threads);
    if (cfg.algo == "strassen_omp") return strassen_omp(A, B, cfg.cutoff, 1, cfg.threads, cfg.max_par_depth);
    if (cfg.algo == "hybrid") return strassen_omp(A, B, cfg.cutoff, cfg.block, cfg.threads, cfg.max_par_depth);
    throw std::runtime_error("Algoritmo no soportado: " + cfg.algo);
}
// función principal del programa, que parsea los argumentos, genera matrices aleatorias, 
// ejecuta el algoritmo seleccionado varias veces, mide el tiempo de ejecución y verifica la corrección si se solicita.
int main(int argc, char** argv) {
    try {
        Config cfg = parse_args(argc, argv);
        Matrix A = random_matrix(cfg.n, cfg.seed);
        Matrix B = random_matrix(cfg.n, cfg.seed + 1);

        Matrix ref;
        if (cfg.verify) {
            ref = classic_mul(A, B);
        }

        std::vector<double> times_ms;
        Matrix C;

        for (int r = 0; r < cfg.reps; ++r) {
            auto t0 = std::chrono::high_resolution_clock::now();
            C = run_algo(cfg, A, B);
            auto t1 = std::chrono::high_resolution_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            times_ms.push_back(ms);
        }

        double avg_ms = std::accumulate(times_ms.begin(), times_ms.end(), 0.0) / times_ms.size();
        double min_ms = *std::min_element(times_ms.begin(), times_ms.end());
        double max_ms = *std::max_element(times_ms.begin(), times_ms.end());

        double err = -1.0;
        if (cfg.verify) err = max_abs_diff(C, ref);

        std::cout << std::fixed << std::setprecision(4);
        std::cout << "algo=" << cfg.algo
                  << " n=" << cfg.n
                  << " reps=" << cfg.reps
                  << " block=" << cfg.block
                  << " cutoff=" << cfg.cutoff
                  << " threads=" << cfg.threads
                  << " max_par_depth=" << cfg.max_par_depth
                  << " avg_ms=" << avg_ms
                  << " min_ms=" << min_ms
                  << " max_ms=" << max_ms;
        if (cfg.verify) std::cout << " max_abs_diff=" << err;
        std::cout << "\n";

        if (!cfg.csv.empty()) {
            bool exists = static_cast<bool>(std::ifstream(cfg.csv));
            std::ofstream out(cfg.csv, std::ios::app);
            if (!exists) {
                out << "algo,n,reps,block,cutoff,threads,max_par_depth,avg_ms,min_ms,max_ms,max_abs_diff\n";
            }
            out << cfg.algo << "," << cfg.n << "," << cfg.reps << "," << cfg.block << "," << cfg.cutoff
                << "," << cfg.threads << "," << cfg.max_par_depth << "," << avg_ms << "," << min_ms
                << "," << max_ms << "," << err << "\n";
        }

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        print_usage(argv[0]);
        return 1;
    }
    return 0;
}
