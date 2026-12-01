"""Montagem das rotas: ordem das paradas e caminho de rua com A* entre elas.

Toda estratégia liga as paradas com A* no critério tempo. A diferença entre
elas é só quem atende quem e em que ordem. A rota fecha na cozinha, porque
o entregador volta para a base no fim da leva.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from busca import a_estrela
from grafo import Grafo


@dataclass
class Rota:
    estrategia: str
    entregador: str
    paradas: list[str]
    caminho: list[str]
    distancia_km: float
    tempo_min: float
    nos_expandidos: int
    chegada_min: list[float] = field(default_factory=list)
    pedidos: int = 0

    @property
    def n_paradas(self) -> int:
        return len(self.paradas)


def ordem_de_chegada(pedidos: pd.DataFrame) -> list[str]:
    """Primeira vez que cada bairro aparece, na ordem em que os pedidos entraram."""
    vistos: list[str] = []
    ordenado = pedidos.sort_values(["horario", "id_pedido"])
    for id_no in ordenado["id_no"]:
        if id_no not in vistos:
            vistos.append(id_no)
    return vistos


def pedidos_por_parada(pedidos: pd.DataFrame) -> dict[str, int]:
    return {str(no): int(qtd) for no, qtd in pedidos.groupby("id_no").size().items()}


def dividir_em_blocos(paradas: list[str], k: int) -> list[list[str]]:
    """Reparte a lista em k blocos contíguos, o mais equilibrados possível."""
    blocos: list[list[str]] = []
    n = len(paradas)
    base, resto = divmod(n, k)
    inicio = 0
    for i in range(k):
        tamanho = base + (1 if i < resto else 0)
        blocos.append(paradas[inicio : inicio + tamanho])
        inicio += tamanho
    return blocos


def _ligar(grafo: Grafo, estrategia: str, entregador: str, paradas: list[str], contagem: dict[str, int]) -> Rota:
    if not paradas:
        return Rota(estrategia, entregador, [], [grafo.deposito], 0.0, 0.0, 0, [], 0)

    pontos = [grafo.deposito, *paradas, grafo.deposito]
    caminho: list[str] = [grafo.deposito]
    distancia = 0.0
    tempo = 0.0
    expandidos = 0
    chegadas: list[float] = []
    for indice, (origem, destino) in enumerate(zip(pontos, pontos[1:])):
        trecho = a_estrela(grafo, origem, destino, criterio="tempo")
        if trecho.caminho[0] != origem or trecho.caminho[-1] != destino:
            raise RuntimeError("O A* devolveu um trecho que não liga as paradas pedidas.")
        caminho.extend(trecho.caminho[1:])
        distancia += trecho.distancia_km
        tempo += trecho.tempo_min
        expandidos += trecho.nos_expandidos
        # A última perna volta para a cozinha e não é uma entrega.
        if indice < len(paradas):
            chegadas.append(tempo)
    return Rota(
        estrategia=estrategia,
        entregador=entregador,
        paradas=list(paradas),
        caminho=caminho,
        distancia_km=distancia,
        tempo_min=tempo,
        nos_expandidos=expandidos,
        chegada_min=chegadas,
        pedidos=sum(contagem.get(no, 0) for no in paradas),
    )


def rota_ordem_fixa(grafo: Grafo, estrategia: str, entregador: str, paradas: list[str], contagem: dict[str, int]) -> Rota:
    return _ligar(grafo, estrategia, entregador, paradas, contagem)


def rota_vizinho_mais_proximo(
    grafo: Grafo,
    estrategia: str,
    entregador: str,
    paradas: list[str],
    contagem: dict[str, int],
) -> Rota:
    """A cada passo, a próxima parada é a de menor tempo de A* a partir da atual."""
    restantes = set(paradas)
    ordem: list[str] = []
    atual = grafo.deposito
    while restantes:
        melhor = min(
            restantes,
            key=lambda no: (a_estrela(grafo, atual, no, criterio="tempo").tempo_min, no),
        )
        ordem.append(melhor)
        restantes.remove(melhor)
        atual = melhor
    return _ligar(grafo, estrategia, entregador, ordem, contagem)
