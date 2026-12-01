"""Agrupamento das paradas do pico: K-Means (frota fixa) e DBSCAN (comparação)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

from grafo import Grafo


@dataclass
class ResultadoKMeans:
    k: int
    rotulos: dict[str, int]
    inercia: float
    silhueta: float
    centros: np.ndarray
    pesos: dict[str, float]


@dataclass
class CurvaK:
    k: int
    inercia: float
    silhueta: float


@dataclass
class ResultadoDBSCAN:
    eps: float
    min_samples: int
    rotulos: dict[str, int]
    n_clusters: int
    n_ruido: int
    silhueta: float | None


def _matriz(grafo: Grafo, paradas: list[str]) -> np.ndarray:
    return np.array([grafo.coord[no] for no in paradas], dtype=float)


def _silhueta(coords: np.ndarray, rotulos: np.ndarray, pesos: np.ndarray | None = None) -> float | None:
    # A silhueta que reportamos é só geográfica, para comparar K-Means e DBSCAN
    # com a mesma conta. O peso dos pedidos entra na inércia do K-Means.
    del pesos
    validos = rotulos >= 0
    grupos = set(int(r) for r in rotulos[validos].tolist())
    if len(grupos) < 2 or int(validos.sum()) <= len(grupos):
        return None
    return float(silhouette_score(coords[validos], rotulos[validos]))


def avaliar_ks(grafo: Grafo, paradas: list[str], pesos: dict[str, float], k_min: int = 2, k_max: int = 8) -> list[CurvaK]:
    coords = _matriz(grafo, paradas)
    peso = np.array([pesos[no] for no in paradas], dtype=float)
    limite = min(k_max, len(paradas) - 1)
    curva = []
    for k in range(k_min, limite + 1):
        modelo = KMeans(n_clusters=k, random_state=42, n_init=10)
        rotulos = modelo.fit_predict(coords, sample_weight=peso)
        curva.append(CurvaK(k=k, inercia=float(modelo.inertia_), silhueta=float(_silhueta(coords, rotulos, peso))))
    return curva


def agrupar_kmeans(grafo: Grafo, paradas: list[str], pesos: dict[str, float], k: int = 3) -> ResultadoKMeans:
    coords = _matriz(grafo, paradas)
    peso = np.array([pesos[no] for no in paradas], dtype=float)
    modelo = KMeans(n_clusters=k, random_state=42, n_init=10)
    rotulos = modelo.fit_predict(coords, sample_weight=peso)
    silhueta = _silhueta(coords, rotulos, peso)
    if silhueta is None:
        raise ValueError("Não foi possível calcular a silhueta do K-Means.")
    return ResultadoKMeans(
        k=k,
        rotulos={no: int(rotulo) for no, rotulo in zip(paradas, rotulos)},
        inercia=float(modelo.inertia_),
        silhueta=silhueta,
        centros=modelo.cluster_centers_.copy(),
        pesos=dict(pesos),
    )


def _eps_pela_distancia(coords: np.ndarray, percentil: float) -> float:
    """Eps a partir da distância de cada ponto ao vizinho mais próximo."""
    vizinhos = min(2, len(coords))
    modelo = NearestNeighbors(n_neighbors=vizinhos)
    modelo.fit(coords)
    distancias, _ = modelo.kneighbors(coords)
    # Coluna 1 é o vizinho mais próximo (a coluna 0 é o próprio ponto).
    coluna = 1 if distancias.shape[1] > 1 else 0
    return float(np.percentile(distancias[:, coluna], percentil))


def agrupar_dbscan(grafo: Grafo, paradas: list[str], percentil_eps: float, min_samples: int) -> ResultadoDBSCAN:
    coords = _matriz(grafo, paradas)
    eps = _eps_pela_distancia(coords, percentil_eps)
    # eps pequeno demais vira tudo ruído; um piso evita o caso degenerado.
    eps = max(eps, 1e-3)
    modelo = DBSCAN(eps=eps, min_samples=min_samples)
    rotulos_arr = modelo.fit_predict(coords)
    rotulos = {no: int(rotulo) for no, rotulo in zip(paradas, rotulos_arr)}
    grupos = {rotulo for rotulo in rotulos.values() if rotulo >= 0}
    return ResultadoDBSCAN(
        eps=eps,
        min_samples=min_samples,
        rotulos=rotulos,
        n_clusters=len(grupos),
        n_ruido=sum(1 for rotulo in rotulos.values() if rotulo < 0),
        silhueta=_silhueta(coords, rotulos_arr, None),
    )


def nomear_entregadores(grafo: Grafo, resultado: ResultadoKMeans) -> dict[int, str]:
    """Numera os grupos pela posição do centróide em volta da cozinha.

    O grupo mais a leste vem primeiro e a numeração segue no sentido anti-horário.
    Assim o 'Entregador 1' não muda quando rodamos de novo.
    """
    dx = resultado.centros[:, 0] - grafo.coord[grafo.deposito][0]
    dy = resultado.centros[:, 1] - grafo.coord[grafo.deposito][1]
    angulo = np.arctan2(dy, dx)
    ordem = list(np.argsort(angulo))
    return {int(rotulo): f"Entregador {i + 1}" for i, rotulo in enumerate(ordem)}


def grupos_do_kmeans(resultado: ResultadoKMeans, nomes: dict[int, str]) -> dict[str, list[str]]:
    grupos: dict[str, list[str]] = {nome: [] for nome in nomes.values()}
    for no, rotulo in resultado.rotulos.items():
        grupos[nomes[rotulo]].append(no)
    for paradas in grupos.values():
        paradas.sort()
    return grupos


def tabela_clusters(grafo: Grafo, resultado: ResultadoKMeans, nomes: dict[int, str], pedidos: pd.DataFrame) -> pd.DataFrame:
    contagem = pedidos.groupby("id_no").size().to_dict()
    linhas = []
    for no, rotulo in resultado.rotulos.items():
        x, y = grafo.coord[no]
        linhas.append(
            {
                "id_no": no,
                "bairro": grafo.nome[no],
                "x_km": x,
                "y_km": y,
                "cluster": rotulo,
                "entregador": nomes[rotulo],
                "pedidos": int(contagem.get(no, 0)),
            }
        )
    return pd.DataFrame(linhas).sort_values(["entregador", "bairro"]).reset_index(drop=True)
