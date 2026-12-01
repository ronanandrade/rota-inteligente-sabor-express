"""Figuras do trabalho. O backend Agg grava PNG sem precisar de janela."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from grafo import Grafo
from rotas import Rota

CORES = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9"]
COR_ALGORITMO = {"A*": "#0072B2", "Dijkstra": "#009E73", "BFS": "#E69F00", "DFS": "#D55E00"}


def _preparar():
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _salvar(fig, caminho: Path) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(caminho, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _ruas(ax, grafo: Grafo, alpha: float = 1.0) -> None:
    vistas = set()
    for origem, vizinhos in grafo.adj.items():
        for destino, _dist, _tempo in vizinhos:
            chave = tuple(sorted((origem, destino)))
            if chave in vistas:
                continue
            vistas.add(chave)
            x1, y1 = grafo.coord[origem]
            x2, y2 = grafo.coord[destino]
            avenida = grafo.tipo_via[(origem, destino)] == "avenida"
            ax.plot(
                [x1, x2],
                [y1, y2],
                color="#3d3d3d" if avenida else "#c8c8c8",
                lw=2.4 if avenida else 1.05,
                alpha=alpha,
                zorder=2 if avenida else 1,
                solid_capstyle="round",
            )


def _base(ax, grafo: Grafo, titulo: str) -> None:
    ax.set_title(titulo)
    ax.set_xlabel("leste (km)")
    ax.set_ylabel("norte (km)")
    ax.set_aspect("equal")
    ax.grid(True, color="#eeeeee", zorder=0)
    xs = [p[0] for p in grafo.coord.values()]
    ys = [p[1] for p in grafo.coord.values()]
    margem = 0.35
    ax.set_xlim(min(xs) - margem, max(xs) + margem)
    ax.set_ylim(min(ys) - margem, max(ys) + margem)


def _rotulo(ax, grafo: Grafo, id_no: str, dx: float = 0, dy: float = 6) -> None:
    x, y = grafo.coord[id_no]
    ax.annotate(
        grafo.nome[id_no],
        (x, y),
        textcoords="offset points",
        xytext=(dx, dy),
        ha="center",
        va="bottom" if dy >= 0 else "top",
        fontsize=6.5,
        color="#1a1a1a",
        zorder=6,
        bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.78},
    )


def desenhar_grafo(grafo: Grafo, caminho: Path) -> None:
    _preparar()
    fig, ax = plt.subplots(figsize=(13.2, 11.2))
    _ruas(ax, grafo)
    for id_no in grafo.nos_ids():
        if id_no == grafo.deposito:
            continue
        x, y = grafo.coord[id_no]
        tipo = grafo.tipo[id_no]
        if tipo == "praca":
            ax.scatter([x], [y], s=46, marker="s", color="#54A24B", zorder=4, edgecolors="white", linewidths=0.4)
        elif tipo == "ponto":
            ax.scatter([x], [y], s=50, marker="^", color="#F58518", zorder=4, edgecolors="white", linewidths=0.4)
        else:
            ax.scatter([x], [y], s=36, color="#4C78A8", zorder=4, edgecolors="white", linewidths=0.4)
        linha = int(id_no[1:]) // 6
        dy = 7 if linha % 2 == 0 else -9
        _rotulo(ax, grafo, id_no, dy=dy)
    x, y = grafo.coord[grafo.deposito]
    ax.scatter([x], [y], s=220, marker="*", color="#E45756", zorder=5, edgecolors="#7a1f1f", linewidths=0.6)
    _rotulo(ax, grafo, grafo.deposito, dy=10)
    _base(ax, grafo, "Centro de Aurélia — grafo usado pela Sabor Express")
    legenda = [
        Line2D([0], [0], color="#3d3d3d", lw=2.4, label="Avenida (mais rápida)"),
        Line2D([0], [0], color="#c8c8c8", lw=1.4, label="Rua local"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#E45756", markersize=14, label="Cozinha (depósito)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#4C78A8", markersize=7, label="Bairro"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#54A24B", markersize=7, label="Praça"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#F58518", markersize=7, label="Ponto de referência"),
    ]
    ax.legend(handles=legenda, loc="center left", bbox_to_anchor=(1.01, 0.5), framealpha=0.95, fontsize=9)
    _salvar(fig, caminho)


def desenhar_clusters(grafo: Grafo, tabela: pd.DataFrame, caminho: Path, titulo: str) -> None:
    _preparar()
    fig, ax = plt.subplots(figsize=(13.5, 11.5))
    _ruas(ax, grafo, alpha=0.95)
    com_pedido = set(tabela["id_no"])
    for id_no in grafo.nos_ids():
        if id_no in com_pedido or id_no == grafo.deposito:
            continue
        x, y = grafo.coord[id_no]
        ax.scatter([x], [y], s=22, color="#bdbdbd", zorder=3)
    entregadores = list(dict.fromkeys(tabela["entregador"]))
    for i, nome in enumerate(entregadores):
        parte = tabela[tabela["entregador"] == nome]
        xs = parte["x_km"].to_numpy()
        ys = parte["y_km"].to_numpy()
        ax.scatter(
            xs,
            ys,
            s=90,
            color=CORES[i % len(CORES)],
            zorder=4,
            edgecolors="white",
            linewidths=0.6,
            label=nome,
        )
        for row in parte.itertuples(index=False):
            ax.annotate(row.bairro, (row.x_km, row.y_km), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=6.5)
    x, y = grafo.coord[grafo.deposito]
    ax.scatter([x], [y], s=220, marker="*", color="#E45756", zorder=5, label="Cozinha")
    _base(ax, grafo, titulo)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), framealpha=0.95, fontsize=9)
    _salvar(fig, caminho)


def desenhar_dbscan(grafo: Grafo, resultados: list, paradas: list[str], caminho: Path) -> None:
    _preparar()
    fig, eixos = plt.subplots(1, len(resultados), figsize=(7.2 * len(resultados), 7.2))
    if len(resultados) == 1:
        eixos = [eixos]
    for ax, resultado in zip(eixos, resultados):
        _ruas(ax, grafo, alpha=0.7)
        for id_no in paradas:
            x, y = grafo.coord[id_no]
            rotulo = resultado.rotulos[id_no]
            if rotulo < 0:
                ax.scatter([x], [y], s=70, marker="x", color="#666666", zorder=4)
            else:
                ax.scatter([x], [y], s=80, color=CORES[rotulo % len(CORES)], zorder=4, edgecolors="white")
        x, y = grafo.coord[grafo.deposito]
        ax.scatter([x], [y], s=160, marker="*", color="#E45756", zorder=5)
        silhueta = "n/d" if resultado.silhueta is None else f"{resultado.silhueta:.3f}"
        _base(
            ax,
            grafo,
            f"DBSCAN  eps={resultado.eps:.2f} km  min={resultado.min_samples}\n"
            f"{resultado.n_clusters} grupos, {resultado.n_ruido} ruído, silhueta {silhueta}",
        )
    fig.suptitle("DBSCAN nas paradas do almoço (x = ruído)", fontsize=14)
    _salvar(fig, caminho)


def _tracar_rota(ax, grafo: Grafo, rota: Rota, cor: str, com_nomes: bool) -> None:
    xs = [grafo.coord[no][0] for no in rota.caminho]
    ys = [grafo.coord[no][1] for no in rota.caminho]
    ax.plot(xs, ys, color=cor, lw=2.4, zorder=3, solid_capstyle="round")
    for ordem, no in enumerate(rota.paradas, start=1):
        x, y = grafo.coord[no]
        ax.scatter([x], [y], s=150, color="white", zorder=4, edgecolors=cor, linewidths=2.0)
        ax.text(x, y, str(ordem), ha="center", va="center", fontsize=8, color=cor, zorder=5, fontweight="bold")
        if com_nomes:
            ax.annotate(
                grafo.nome[no],
                (x, y),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=7,
                color="#222222",
            )
    x, y = grafo.coord[grafo.deposito]
    ax.scatter([x], [y], s=200, marker="*", color="#E45756", zorder=6, edgecolors="#7a1f1f", linewidths=0.4)


def desenhar_rotas(grafo: Grafo, rotas: list[Rota], caminho: Path) -> None:
    _preparar()
    fig, eixos = plt.subplots(2, 2, figsize=(13.5, 12.2))
    paineis = list(eixos.ravel())
    for ax, rota, cor in zip(paineis, rotas, CORES):
        _ruas(ax, grafo, alpha=0.45)
        _tracar_rota(ax, grafo, rota, cor, com_nomes=False)
        _base(ax, grafo, f"{rota.entregador}: {rota.tempo_min:.1f} min, {rota.distancia_km:.1f} km")
    ax = paineis[3]
    _ruas(ax, grafo, alpha=0.45)
    for rota, cor in zip(rotas, CORES):
        xs = [grafo.coord[no][0] for no in rota.caminho]
        ys = [grafo.coord[no][1] for no in rota.caminho]
        ax.plot(xs, ys, color=cor, lw=2.2, zorder=3, label=f"{rota.entregador} ({rota.tempo_min:.0f} min)")
        for ordem, no in enumerate(rota.paradas, start=1):
            x, y = grafo.coord[no]
            ax.scatter([x], [y], s=70, color=cor, zorder=4, edgecolors="white", linewidths=0.4)
            ax.text(x, y + 0.08, str(ordem), ha="center", va="bottom", fontsize=7, color=cor)
    x, y = grafo.coord[grafo.deposito]
    ax.scatter([x], [y], s=180, marker="*", color="#E45756", zorder=6)
    _base(ax, grafo, "As três rotas juntas")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.92)
    fig.suptitle("Rotas da proposta (K-Means + vizinho mais próximo + A*)", fontsize=14)
    fig.text(0.5, 0.01, "O número é a ordem da visita. Cada rota sai da cozinha e volta para ela.", ha="center", fontsize=9, color="#444444")
    _salvar(fig, caminho)


def desenhar_exemplo(grafo: Grafo, caminhos: dict[str, list[str]], destino: str, caminho: Path, titulos: dict[str, str] | None = None) -> None:
    _preparar()
    fig, eixos = plt.subplots(2, 2, figsize=(12.5, 11.2))
    for ax, (nome, trilha) in zip(eixos.ravel(), caminhos.items()):
        _ruas(ax, grafo, alpha=0.55)
        xs = [grafo.coord[no][0] for no in trilha]
        ys = [grafo.coord[no][1] for no in trilha]
        ax.plot(xs, ys, color=COR_ALGORITMO.get(nome, "#0072B2"), lw=2.6, zorder=3)
        ax.scatter(xs, ys, s=18, color=COR_ALGORITMO.get(nome, "#0072B2"), zorder=4)
        xd, yd = grafo.coord[grafo.deposito]
        xf, yf = grafo.coord[destino]
        ax.scatter([xd], [yd], s=120, marker="*", color="#E45756", zorder=5)
        ax.scatter([xf], [yf], s=60, marker="o", color="#111111", zorder=5)
        _base(ax, grafo, (titulos or {}).get(nome, nome))
    fig.suptitle(f"Caminho da cozinha até {grafo.nome[destino]}", fontsize=14)
    fig.subplots_adjust(hspace=0.38, wspace=0.16, top=0.88)
    _salvar(fig, caminho)


def desenhar_comparacao_busca(resumo: pd.DataFrame, caminho: Path) -> None:
    _preparar()
    parte = resumo[resumo["criterio"].isin(["tempo", "nao_ponderado"])].copy()
    # Uma linha por algoritmo: A* e Dijkstra no critério tempo, BFS e DFS sem peso.
    ordem = ["A*", "Dijkstra", "BFS", "DFS"]
    parte = parte[parte["algoritmo"].isin(ordem)]
    parte = parte.drop_duplicates("algoritmo").set_index("algoritmo").loc[ordem]
    fig, eixos = plt.subplots(1, 3, figsize=(13.2, 4.4))
    cores = [COR_ALGORITMO[nome] for nome in ordem]
    eixos[0].bar(ordem, parte["tempo_medio_min"], color=cores)
    eixos[0].set_title("Tempo médio do caminho")
    eixos[0].set_ylabel("minutos")
    eixos[1].bar(ordem, parte["nos_expandidos_medios"], color=cores)
    eixos[1].set_title("Nós expandidos (média)")
    eixos[1].set_ylabel("nós")
    eixos[2].bar(ordem, parte["runtime_mediano_ms"], color=cores)
    eixos[2].set_title("Tempo de CPU (mediana)")
    eixos[2].set_ylabel("milissegundos")
    for ax in eixos:
        ax.grid(True, axis="y", color="#eeeeee")
        ax.set_axisbelow(True)
    fig.suptitle("Busca da cozinha até os bairros e entre pares sorteados", fontsize=13)
    _salvar(fig, caminho)


def desenhar_comparacao_rotas(tabela: pd.DataFrame, caminho: Path) -> None:
    _preparar()
    fig, eixos = plt.subplots(2, 2, figsize=(11.6, 8.0))
    rotulos = ["Manual", "Chegada", "KM + ordem", "Proposta"]
    pares = [
        (eixos[0, 0], "distancia_total_km", "Distância total (km)"),
        (eixos[0, 1], "tempo_total_min", "Tempo total da frota (min)"),
        (eixos[1, 0], "makespan_min", "Makespan: entregador mais lento (min)"),
        (eixos[1, 1], "tempo_medio_entrega_min", "Tempo médio até a entrega (min)"),
    ]
    for ax, coluna, titulo in pares:
        valores = tabela[coluna].to_numpy()
        barras = ax.bar(rotulos, valores, color=CORES[: len(valores)])
        ax.set_title(titulo)
        ax.grid(True, axis="y", color="#eeeeee")
        ax.set_axisbelow(True)
        topo = max(valores) if len(valores) else 1
        ax.set_ylim(0, topo * 1.18)
        for barra, valor in zip(barras, valores):
            ax.text(barra.get_x() + barra.get_width() / 2, barra.get_height(), f"{valor:.1f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("Estratégias de rota no pico do almoço", fontsize=14)
    fig.text(
        0.5,
        0.01,
        "Manual: 1 entregador na ordem de chegada.  Chegada: 3 entregadores na ordem de chegada.  "
        "KM + ordem: K-Means sem reordenar.  Proposta: K-Means + vizinho mais próximo.",
        ha="center",
        fontsize=8,
        color="#444444",
    )
    fig.subplots_adjust(hspace=0.38, wspace=0.22, bottom=0.12)
    _salvar(fig, caminho)


def desenhar_qualidade_clusters(curva: list, k_escolhido: int, caminho: Path) -> None:
    _preparar()
    ks = [item.k for item in curva]
    inercias = [item.inercia for item in curva]
    silhuetas = [item.silhueta for item in curva]
    fig, eixos = plt.subplots(1, 2, figsize=(10.5, 4.2))
    eixos[0].plot(ks, inercias, marker="o", color="#0072B2")
    eixos[0].axvline(k_escolhido, color="#E45756", ls="--", label=f"k = {k_escolhido} (frota)")
    eixos[0].set_xlabel("k")
    eixos[0].set_ylabel("inércia")
    eixos[0].set_title("Inércia do K-Means")
    eixos[0].legend(fontsize=8)
    eixos[1].plot(ks, silhuetas, marker="o", color="#009E73")
    eixos[1].axvline(k_escolhido, color="#E45756", ls="--", label=f"k = {k_escolhido} (frota)")
    eixos[1].set_xlabel("k")
    eixos[1].set_ylabel("silhueta")
    eixos[1].set_title("Silhueta do K-Means")
    eixos[1].set_ylim(-0.05, 1.0)
    eixos[1].legend(fontsize=8)
    for ax in eixos:
        ax.set_xticks(ks)
        ax.grid(True, color="#eeeeee")
    _salvar(fig, caminho)
