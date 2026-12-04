import argparse
from pathlib import Path
from shutil import copytree
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
import pandas as pd
import matplotlib.pyplot as plt

def measure(command, cwd=None):
    result = subprocess.run(command, cwd=cwd, check=True, text=True, stdout=subprocess.PIPE)
    for line in result.stdout.splitlines():
        if line.startswith('N='):
            return dict(field.split('=', 1) for field in line.split())
    raise RuntimeError(f'Сводка замера отсутствует в выводе:\n{result.stdout}')


def main():
    parser = argparse.ArgumentParser(description='Сравнение МКР (MPI + Якоби) и МКЭ (FEniCS)')
    parser.add_argument('--cells', type=int, default=128, help='число ячеек (по умолчанию 128)')
    parser.add_argument('--processes', type=int, nargs='+', default=[1, 2, 4],
                        help='число процессов для каждого замера (по умолчанию 1 2 4)')
    parser.add_argument('--repeats', type=int, default=3, help='число повторов (по умолчанию 3)')
    args = parser.parse_args()
    processes = sorted({1, *args.processes})
    if processes[0] < 1 or processes[-1] >= args.cells or args.repeats < 1:
        parser.error('требуется 1 ≤ число процессов < число ячеек и хотя бы один повтор')

    source_dir = Path(__file__).resolve().parent
    with TemporaryDirectory(prefix='laba7-') as tmp:
        binary = Path(tmp) / 'laba7'
        solution = Path(tmp) / 'solution.csv'
        export_dir = Path(tmp) / 'export'
        subprocess.run(['mpicc', '-std=c11', '-O3', '-Wall', '-Wextra', '-Wpedantic',
                        str(source_dir / 'laba7.c'), '-lm', '-o', str(binary)], check=True)

        print(f'Ячеек: {args.cells}, замеров на процесс: {args.repeats}', flush=True)
        print('Процессы |  МКР, с  | S МКР |  МКЭ, с  | S МКЭ | Итерации | Невязка МКР | Отн. ошибка L2',
              flush=True)
        for p in processes:
            mpi = ['mpirun', '-n', str(p)]
            fd = []
            fem = []
            for k in range(1, args.repeats + 1):
                command = [*mpi, str(binary), str(args.cells)]
                if p == 1 and k == 1:
                    export_dir.mkdir()
                    fd.append(measure([*command, '--export'], cwd=export_dir))
                    copytree(export_dir, source_dir / 'results', dirs_exist_ok=True)
                    solution_path = export_dir / 'solution.csv'
                else:
                    fd.append(measure([*command, str(solution)]))
                    solution_path = solution
                data = pd.read_csv(solution_path)
                plt.plot(data.x, data.u)
                plt.grid(); plt.xlabel('x'); plt.ylabel('y')
                plt.savefig(f"result_{k}.png", dpi=300, bbox_inches="tight")

                fem.append(measure([*mpi, sys.executable, str(source_dir / 'solve.py'),
                                    str(args.cells), str(solution_path)]))

            fd_time = median(float(row['time_s']) for row in fd)
            fem_time = median(float(row['time_s']) for row in fem)
            residual = max(float(row['residual']) for row in fd)
            error = max(float(row['rel_l2']) for row in fem)
            if p == 1:
                fd_base, fem_base = fd_time, fem_time
            print(f"{p:8d} | {fd_time:8.6f} | {fd_base / fd_time:5.3f} | "
                  f"{fem_time:8.6f} | {fem_base / fem_time:5.3f} | {fd[0]['iterations']:>8} | "
                  f"{residual:11.3e} | {error:14.3e}", flush=True)


if __name__ == '__main__':
    main()
