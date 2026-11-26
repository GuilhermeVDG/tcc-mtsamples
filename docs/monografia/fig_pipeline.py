import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
INK="#191919"; INK2="#666666"
fig, ax = plt.subplots(figsize=(10, 4.6)); ax.set_xlim(0,100); ax.set_ylim(0,46); ax.axis("off")
def box(x,y,w,h,title,lines,color="#cce3fd"):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.4,rounding_size=1.2",fc=color,ec="#1757ac",lw=1))
    ax.text(x+w/2,y+h-2.2,title,ha="center",va="top",fontsize=9.5,weight="bold",color=INK)
    ax.text(x+w/2,y+h-6.2,"\n".join(lines),ha="center",va="top",fontsize=7.8,color=INK,linespacing=1.35)
def arrow(x1,y1,x2,y2):
    ax.annotate("",xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle="-|>",color=INK2,lw=1.2))
box(1,24,17,20,"1. Corpus",["MTSamples (Kaggle)","4.999 registros","40 categorias","SHA-256 conferido"])
box(22,24,19,20,"2. Construção",["remoção de vazios","deduplicação por texto","agregação de rótulos","variantes A, B, S0, C1, C2","auditoria por amostragem"])
box(45,24,19,20,"3. Protocolo",["5 folds com estratificação","iterativa (semente 42)","ajuste só no treino","(C, limiares, parada)","sem vazamento"])
box(68,24,31,20,"4. Modelos (mesmos folds)",["Clássicos supervisionados:","BR, ECC, LP, ML-kNN","Modelo de decisão sem treino:","Jev (noul por rótulo + choice)","saída: escores out-of-fold"],color="#e6f0fc")
box(22,1,33,18,"5. Estratégias de decisão",["limiar 0,5 | global | por rótulo","garantia de ao menos um rótulo","top-1 (classe única)","escolhidas no conjunto de ajuste"])
box(60,1,39,18,"6. Avaliação e análise",["macro-F1 (principal), micro, samples,","exact match, Hamming, Brier, ECE","t corrigido, Friedman/Nemenyi, bootstrap","custo, tempo e análise de erros"])
arrow(18.6,34,21.4,34); arrow(41.6,34,44.4,34); arrow(64.6,34,67.4,34)
arrow(83.5,23.2,46,19.8); arrow(55.6,10,59.4,10)
fig.tight_layout(); fig.savefig("fig/pipeline.png",dpi=300,facecolor="white")
