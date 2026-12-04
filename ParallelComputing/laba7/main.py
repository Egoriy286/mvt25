from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import os

source_dir = Path(__file__).resolve().parent
data = pd.read_csv(os.path.join(source_dir,'results/solution.csv'))

plt.plot(data.x, data.u)
plt.grid(); plt.xlabel('x'); plt.ylabel('y')
plt.show()
