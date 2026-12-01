"""Testes dos algoritmos em um grafo pequeno e no mapa da Sabor Express."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from avaliacao import folga_da_heuristica, pares_de_teste, reducao_percentual
from busca import a_estrela, busca_largura, busca_profundidade, dijkstra
from gerar_cidade import N_COLUNAS, N_LINHAS, gerar
from grafo import Grafo
from rotas import ordem_de_chegada, rota_vizinho_mais_proximo


def _grafo_pequeno() -> Grafo:
    """Losango em que o caminho de cima é mais curto e o de baixo é mais rápido."""
    nos = pd.DataFrame(
        [
            {"id": "A", "nome": "A", "tipo": "deposito", "x_km": 0.0, "y_km": 0.0},
            {"id": "B", "nome": "B", "tipo": "bairro", "x_km": 1.0, "y_km": 0.4},
            {"id": "C", "nome": "C", "tipo": "bairro", "x_km": 1.0, "y_km": -0.4},
            {"id": "D", "nome": "D", "tipo": "bairro", "x_km": 2.0, "y_km": 0.0},
        ]
    )
    # A-B-D é mais curto (2,8 km) e mais lento. A-C-D é mais longo e mais rápido (4 min).
    # As distâncias ficam acima da linha reta para a heurística ser admissível.
    arestas = pd.DataFrame(
        [
            {"origem": "A", "destino": "B", "distancia_km": 1.4, "tempo_min": 5.0, "velocidade_kmh": 16.8, "tipo_via": "rua"},
            {"origem": "B", "destino": "D", "distancia_km": 1.4, "tempo_min": 5.0, "velocidade_kmh": 16.8, "tipo_via": "rua"},
            {"origem": "A", "destino": "C", "distancia_km": 1.6, "tempo_min": 2.0, "velocidade_kmh": 48.0, "tipo_via": "avenida"},
            {"origem": "C", "destino": "D", "distancia_km": 1.6, "tempo_min": 2.0, "velocidade_kmh": 48.0, "tipo_via": "avenida"},
        ]
    )
    return Grafo(nos, arestas)


class TesteGrafoPequeno(unittest.TestCase):
    def setUp(self):
        self.grafo = _grafo_pequeno()

    def test_a_estrela_coincide_com_dijkstra_no_tempo(self):
        estrela = a_estrela(self.grafo, "A", "D", "tempo")
        dij = dijkstra(self.grafo, "A", "D", "tempo")
        self.assertAlmostEqual(estrela.tempo_min, 4.0)
        self.assertAlmostEqual(estrela.tempo_min, dij.tempo_min)
        self.assertEqual(estrela.caminho, ["A", "C", "D"])

    def test_a_estrela_menor_distancia(self):
        estrela = a_estrela(self.grafo, "A", "D", "distancia")
        self.assertAlmostEqual(estrela.distancia_km, 2.8)
        self.assertEqual(estrela.caminho, ["A", "B", "D"])

    def test_bfs_minimiza_saltos_e_nao_o_tempo(self):
        largura = busca_largura(self.grafo, "A", "D")
        self.assertEqual(largura.saltos, 2)
        self.assertGreaterEqual(largura.tempo_min, a_estrela(self.grafo, "A", "D", "tempo").tempo_min)

    def test_dfs_devolve_caminho_valido(self):
        profundidade = busca_profundidade(self.grafo, "A", "D")
        self.assertEqual(profundidade.caminho[0], "A")
        self.assertEqual(profundidade.caminho[-1], "D")
        for a, b in zip(profundidade.caminho, profundidade.caminho[1:]):
            self.assertIn((a, b), self.grafo.peso)

    def test_heuristica_nao_superestima(self):
        for destino in ("B", "C", "D"):
            otimo = dijkstra(self.grafo, "A", destino, "tempo").tempo_min
            self.assertLessEqual(self.grafo.heuristica("A", destino, "tempo"), otimo + 1e-9)


class TesteMapaSaborExpress(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nos, cls.arestas, cls.pedidos = gerar(RAIZ / "data")
        cls.grafo = Grafo(cls.nos, cls.arestas)

    def test_tamanho_do_mapa(self):
        self.assertEqual(len(self.nos), N_LINHAS * N_COLUNAS)
        self.assertEqual(len(self.arestas), 60)
        self.assertEqual(len(self.pedidos), 28)
        self.assertEqual(self.pedidos["id_no"].nunique(), 18)
        self.assertNotIn(self.grafo.deposito, set(self.pedidos["id_no"]))

    def test_avenidas_sao_mais_rapidas(self):
        avenidas = self.arestas.loc[self.arestas["tipo_via"] == "avenida", "velocidade_kmh"].mean()
        ruas = self.arestas.loc[self.arestas["tipo_via"] == "rua", "velocidade_kmh"].mean()
        self.assertGreater(avenidas, ruas)

    def test_bfs_respeita_a_grade(self):
        # n00 é o canto sudoeste. A cozinha está na linha 2, coluna 3.
        hops = abs(0 - 2) + abs(0 - 3)
        resultado = busca_largura(self.grafo, self.grafo.deposito, "n00")
        self.assertEqual(resultado.saltos, hops)

    def test_a_estrela_otimo_e_nao_expande_mais_que_dijkstra(self):
        pares = [(self.grafo.deposito, no) for no in ("n00", "n05", "n35", "n30", "n11")]
        for origem, destino in pares:
            estrela = a_estrela(self.grafo, origem, destino, "tempo")
            dij = dijkstra(self.grafo, origem, destino, "tempo")
            largura = busca_largura(self.grafo, origem, destino)
            profundidade = busca_profundidade(self.grafo, origem, destino)
            self.assertAlmostEqual(estrela.tempo_min, dij.tempo_min, places=6)
            self.assertLessEqual(estrela.nos_expandidos, dij.nos_expandidos)
            self.assertLessEqual(estrela.tempo_min, largura.tempo_min + 1e-6)
            self.assertLessEqual(estrela.tempo_min, profundidade.tempo_min + 1e-6)
            self.assertLessEqual(largura.saltos, profundidade.saltos)

    def test_heuristica_admissivel_nos_pares(self):
        folga = folga_da_heuristica(self.grafo, pares_de_teste(self.grafo))
        self.assertGreaterEqual(folga, -1e-6)

    def test_rota_visita_cada_parada_uma_vez_e_volta(self):
        paradas = ordem_de_chegada(self.pedidos)
        contagem = {no: 1 for no in paradas}
        # Um subconjunto pequeno para o teste não ficar pesado.
        amostra = paradas[:6]
        rota = rota_vizinho_mais_proximo(self.grafo, "teste", "Entregador 1", amostra, contagem)
        self.assertEqual(sorted(rota.paradas), sorted(amostra))
        self.assertEqual(len(rota.paradas), len(set(rota.paradas)))
        self.assertEqual(rota.caminho[0], self.grafo.deposito)
        self.assertEqual(rota.caminho[-1], self.grafo.deposito)
        self.assertEqual(len(rota.chegada_min), len(amostra))
        self.assertEqual(rota.chegada_min, sorted(rota.chegada_min))

    def test_reducao_percentual(self):
        self.assertAlmostEqual(reducao_percentual(80, 100), 20.0)
        self.assertAlmostEqual(reducao_percentual(0, 0), 0.0)


if __name__ == "__main__":
    unittest.main()
