
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results.csv")
for algo in df["algo"].unique():
    sub = df[df["algo"] == algo]
    plt.figure()
    plt.plot(sub["n"], sub["avg_ms"], marker="o")
    plt.xlabel("n")
    plt.ylabel("avg_ms")
    plt.title(f"Tiempo promedio - {algo}")
    plt.grid(True)
    plt.savefig(f"time_{algo}.png", bbox_inches="tight")
