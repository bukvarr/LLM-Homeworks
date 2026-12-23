"""Plot the measured GRPO reward history."""
from pathlib import Path
from math_task import rows


def main():
    import matplotlib.pyplot as plt
    history=rows("runs/grpo/rewards.jsonl", key="step")
    if not history:raise ValueError("No GRPO reward history")
    steps=[x["step"] for x in history]; rewards=[x["reward"] for x in history]
    if steps!=list(range(1,len(steps)+1)):raise ValueError("Reward history has missing/duplicate steps")
    fig,ax=plt.subplots(figsize=(8,4.5));ax.plot(steps,rewards,alpha=.55,label="per-update mean")
    if len(rewards)>=5:
        width=min(9,len(rewards)); smooth=[sum(rewards[max(0,i-width+1):i+1])/len(rewards[max(0,i-width+1):i+1]) for i in range(len(rewards))]
        ax.plot(steps,smooth,linewidth=2,label=f"trailing mean ({width})")
    ax.set(xlabel="Optimizer step",ylabel="Mean binary reward",ylim=(-.03,1.03),title="GRPO reward on sampled training rollouts")
    ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig("reward_curve.png",dpi=160);plt.close(fig)
    print(f"Saved reward_curve.png ({len(history)} updates)")

if __name__=="__main__":main()
