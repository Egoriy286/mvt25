#include <mpi.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define K 0.1
#define TOL 1e-10
#define MAX_ITER 2000000
#define CHECK_EVERY 50

static int close_file(FILE *file, const char *name) {
    int write_error = ferror(file);
    if (fclose(file) != 0 || write_error) {
        fprintf(stderr, "Не удалось записать %s.\n", name);
        return 0;
    }
    return 1;
}

static int save_solution(const char *name, const double *solution, int inner, double h) {
    FILE *file = fopen(name, "w");
    if (!file) {
        perror(name);
        return 0;
    }
    fputs("x,u\n0,0\n", file);
    for (int i = 0; i < inner; i++) {
        fprintf(file, "%.17g,%.17g\n", (i + 1) * h, solution[i]);
    }
    fputs("1,0\n", file);
    return close_file(file, name);
}

static int save_matrix(const char *name, double A[][4], int inner, char separator) {
    FILE *file = fopen(name, "w");
    if (!file) {
        perror(name);
        return 0;
    }
    for (int i = 0; i < inner; i++) {
        for (int j = 0; j < inner; j++) {
            int offset = j - i;
            double value = 0.0;
            if (offset >= -1 && offset <= 1) {
                value = A[i][offset + 1];
            }
            fprintf(file, "%.17g%c", value, j + 1 == inner ? '\n' : separator);
        }
    }
    return close_file(file, name);
}

static int save_vectors(const double *solution, double A[][4], int inner) {
    FILE *u_file = fopen("u.txt", "w");
    if (!u_file) {
        perror("u.txt");
        return 0;
    }
    FILE *b_file = fopen("b.txt", "w");
    if (!b_file) {
        perror("b.txt");
        fclose(u_file);
        return 0;
    }
    for (int i = 0; i < inner; i++) {
        fprintf(u_file, "%.17g\n", solution[i]);
        fprintf(b_file, "%.17g\n", A[i][3]);
    }
    int u_ok = close_file(u_file, "u.txt");
    int b_ok = close_file(b_file, "b.txt");
    return u_ok && b_ok;
}

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int N = 0;
    if (rank == 0 && (argc == 2 || argc == 3)) {
        char *end;
        errno = 0;
        long cells = strtol(argv[1], &end, 10);
        if (errno == 0 && *end == '\0' && cells >= 2 && cells <= INT_MAX) {
            N = (int)cells;
        }
    }
    MPI_Bcast(&N, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (N < 2 || size >= N) {
        if (rank == 0) {
            fprintf(stderr, "Запуск: %s N [решение.csv | --export], "
                            "где N больше числа процессов.\n", argv[0]);
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    int inner = N - 1;
    int base = inner / size;
    int remainder = inner % size;
    int rows = base + (rank < remainder);
    int first = 1 + rank * base + (rank < remainder ? rank : remainder);
    int left = rank > 0 ? rank - 1 : MPI_PROC_NULL;
    int right = rank + 1 < size ? rank + 1 : MPI_PROC_NULL;

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    double (*A)[4] = malloc((size_t)rows * sizeof(*A));
    double *u = calloc((size_t)rows + 2, sizeof(*u));
    double *u_new = calloc((size_t)rows + 2, sizeof(*u_new));
    if (!A || !u || !u_new) {
        fprintf(stderr, "Процесс %d: не удалось выделить память.\n", rank);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        return EXIT_FAILURE;
    }

    // В каждой своей строке храним три коэффициента и правую часть.
    double h = 1.0 / N;
    double coefficient = K / (h * h);
    for (int i = 0; i < rows; i++) {
        int node = first + i;
        A[i][0] = node > 1 ? -coefficient : 0.0;
        A[i][1] = 2.0 * coefficient;
        A[i][2] = node < inner ? -coefficient : 0.0;
        A[i][3] = 1.0;
    }

    double residual = 1.0;
    int iter = 0;
    for (; iter <= MAX_ITER; iter++) {
        // В двух добавочных ячейках храним значения с соседних процессов.
        if (size > 1) {
            MPI_Sendrecv(&u[1], 1, MPI_DOUBLE, left, 0, &u[rows + 1], 1,
                         MPI_DOUBLE, right, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Sendrecv(&u[rows], 1, MPI_DOUBLE, right, 1, &u[0], 1,
                         MPI_DOUBLE, left, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }

        if (iter % CHECK_EVERY == 0 || iter == MAX_ITER) {
            double local_sum = 0.0, global_sum;
            for (int i = 1; i <= rows; i++) {
                double *a = A[i - 1];
                double r = a[3] - (a[0] * u[i - 1] + a[1] * u[i] + a[2] * u[i + 1]);
                local_sum += r * r;
            }
            MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            residual = sqrt(global_sum / inner); // ||Au-b||_2 / ||b||_2, где b_i = 1
            if (residual <= TOL || iter == MAX_ITER) {
                break;
            }
        }

        for (int i = 1; i <= rows; i++) {
            double *a = A[i - 1];
            u_new[i] = (a[3] - a[0] * u[i - 1] - a[2] * u[i + 1]) / a[1];
        }
        double *old = u;
        u = u_new;
        u_new = old;
    }

    double elapsed = MPI_Wtime() - start;
    double time;
    MPI_Reduce(&elapsed, &time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    double local_error = 0.0, max_error;
    for (int i = 1; i <= rows; i++) {
        double x = (first + i - 1) * h;
        double exact = x * (1.0 - x) / (2.0 * K);
        local_error = fmax(local_error, fabs(u[i] - exact));
    }
    MPI_Reduce(&local_error, &max_error, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    int status = residual <= TOL ? EXIT_SUCCESS : EXIT_FAILURE;
    if (rank == 0 && status != EXIT_SUCCESS) {
        fprintf(stderr, "Метод Якоби достиг предела %d итераций; невязка %.3e.\n", iter, residual);
    }
    if (status == EXIT_SUCCESS && argc == 3) {
        int export_all = strcmp(argv[2], "--export") == 0;
        double *solution = NULL;
        double (*matrix)[4] = NULL;
        int *counts = NULL, *offsets = NULL;
        if (rank == 0) {
            solution = malloc((size_t)inner * sizeof(*solution));
            counts = malloc((size_t)size * sizeof(*counts));
            offsets = malloc((size_t)size * sizeof(*offsets));
            if (export_all) {
                matrix = malloc((size_t)inner * sizeof(*matrix));
            }
            if (!solution || !counts || !offsets || (export_all && !matrix)) {
                fprintf(stderr, "Не удалось выделить память для сборки результатов.\n");
                MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
                return EXIT_FAILURE;
            }
            int offset = 0;
            for (int p = 0; p < size; p++) {
                counts[p] = base + (p < remainder);
                offsets[p] = offset;
                offset += counts[p];
            }
        }
        MPI_Gatherv(&u[1], rows, MPI_DOUBLE, solution, counts, offsets,
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (export_all) {
            MPI_Datatype row_type;
            MPI_Type_contiguous(4, MPI_DOUBLE, &row_type);
            MPI_Type_commit(&row_type);
            MPI_Gatherv(A, rows, row_type, matrix, counts, offsets, row_type, 0, MPI_COMM_WORLD);
            MPI_Type_free(&row_type);
        }

        if (rank == 0) {
            const char *name = export_all ? "solution.csv" : argv[2];
            int saved = save_solution(name, solution, inner, h);
            if (saved && export_all) {
                saved = save_matrix("A.csv", matrix, inner, ',')
                        && save_matrix("A.txt", matrix, inner, ' ')
                        && save_vectors(solution, matrix, inner);
            }
            status = saved ? EXIT_SUCCESS : EXIT_FAILURE;
        }
        free(offsets);
        free(counts);
        free(matrix);
        free(solution);
    }

    MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank == 0 && status == EXIT_SUCCESS) {
        printf("N=%d processes=%d time_s=%.9f iterations=%d residual=%.6e max_error=%.6e\n",
               N, size, time, iter, residual, max_error);
    }
    free(u_new);
    free(u);
    free(A);
    MPI_Finalize();
    return status;
}
