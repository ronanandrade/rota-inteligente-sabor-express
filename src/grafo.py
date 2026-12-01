"""Grafo da cidade: bairros são nós e ruas são arestas com distância e tempo."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd


class Grafo:
    def __init__(self, nos: pd.DataFrame, arestas: pd.DataFrame):
        self.nos = nos.copy()
        self.arestas = arestas.copy()
        self.coord = {row.id: (float(row.x_km), float(row.y_km)) for row in nos.itertuples(index=False)}
        self.nome = {row.id: row.nome for row in nos.itertuples(index=False)}
        self.tipo = {row.id: row.tipo for row in nos.itertuples(index=False)}
        depositos = [row.id for row in nos.itertuples(index=False) if row.tipo == "deposito"]
        if len(depositos) != 1:
            raise ValueError("O mapa precisa ter exatamente um depósito (a cozinha).")
        self.deposito = depositos[0]

        self.adj: dict[str, list[tuple[str, float, float]]] = {id_no: [] for id_no in self.coord}
        self.peso: dict[tuple[str, str], tuple[float, float]] = {}
        self.tipo_via: dict[tuple[str, str], str] = {}
        for row in arestas.itertuples(index=False):
            a, b = row.origem, row.destino
            dist = float(row.distancia_km)
            tempo = float(row.tempo_min)
            if a == b:
                continue
            self.adj[a].append((b, dist, tempo))
            self.adj[b].append((a, dist, tempo))
            self.peso[(a, b)] = (dist, tempo)
            self.peso[(b, a)] = (dist, tempo)
            self.tipo_via[(a, b)] = row.tipo_via
            self.tipo_via[(b, a)] = row.tipo_via
        for id_no in self.adj:
            self.adj[id_no].sort(key=lambda item: item[0])

        if arestas.empty:
            raise ValueError("O grafo não tem ruas.")
        self.v_max = float(arestas["velocidade_kmh"].max())
        if self.v_max <= 0:
            raise ValueError("A velocidade máxima precisa ser positiva.")

    @classmethod
    def carregar(cls, pasta_data: Path) -> "Grafo":
        nos = pd.read_csv(pasta_data / "nos.csv")
        arestas = pd.read_csv(pasta_data / "arestas.csv")
        return cls(nos, arestas)

    def euclidiana(self, a: str, b: str) -> float:
        x1, y1 = self.coord[a]
        x2, y2 = self.coord[b]
        return math.hypot(x1 - x2, y1 - y2)

    def heuristica(self, a: str, b: str, criterio: str) -> float:
        """Estimativa admissível do custo que ainda falta até o destino.

        Distância: linha reta em km. Nenhuma rua é mais curta que isso.
        Tempo: linha reta na maior velocidade do mapa, em minutos. Nenhuma
        rua é mais rápida que v_max, então a estimativa não passa do custo real.
        """
        linha_reta = self.euclidiana(a, b)
        if criterio == "distancia":
            return linha_reta
        if criterio == "tempo":
            return linha_reta / self.v_max * 60.0
        raise ValueError(f"Critério desconhecido: {criterio}")

    def custo_aresta(self, a: str, b: str, criterio: str) -> float:
        dist, tempo = self.peso[(a, b)]
        return dist if criterio == "distancia" else tempo

    def nos_ids(self) -> list[str]:
        return list(self.coord)
