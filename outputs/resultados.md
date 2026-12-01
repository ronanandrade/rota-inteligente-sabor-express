# Resultados gerados

Mapa com 36 nós e 60 ruas. Pico do almoço: 28 pedidos em 18 paradas. Velocidade máxima do mapa: 41,38 km/h. Folga mínima da heurística (custo ótimo − h): 0,1588 min.

## Busca

| algoritmo | criterio | tempo_medio_min | distancia_media_km | saltos_medios | nos_expandidos_medios | runtime_mediano_ms | pares |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BFS | nao_ponderado | 8,264 | 3,250 | 3,19 | 19,19 | 0,0057 | 43 |
| DFS | nao_ponderado | 62,800 | 20,339 | 19,00 | 20,07 | 0,0120 | 43 |
| A* | tempo | 7,194 | 3,124 | 3,19 | 10,56 | 0,0175 | 43 |
| Dijkstra | tempo | 7,194 | 3,124 | 3,19 | 18,98 | 0,0244 | 43 |

Em 8 de 43 pares (18,60%), o caminho de menor tempo não é o de menor distância. A folga média de distância é 0,014 km e a economia média de tempo é 0,119 min.

## Exemplo: cozinha até Barra Funda

| algoritmo | criterio | tempo_min | distancia_km | saltos | nos_expandidos | runtime_ms |
| --- | --- | --- | --- | --- | --- | --- |
| A* | tempo | 15,472 | 6,068 | 6 | 31 | 0,0417 |
| Dijkstra | tempo | 15,472 | 6,068 | 6 | 36 | 0,0344 |
| BFS | nao_ponderado | 15,472 | 6,068 | 6 | 36 | 0,0088 |
| DFS | nao_ponderado | 103,309 | 32,320 | 30 | 31 | 0,0216 |

## K-Means

k = 3, inércia = 34,215, silhueta = 0,370.

| k | inercia | silhueta |
| --- | --- | --- |
| 2 | 58,455 | 0,358 |
| 3 | 34,215 | 0,370 |
| 4 | 22,686 | 0,311 |
| 5 | 15,514 | 0,340 |
| 6 | 11,131 | 0,386 |
| 7 | 8,447 | 0,356 |
| 8 | 6,031 | 0,336 |

## DBSCAN

| eps_km | min_samples | clusters | ruido | silhueta |
| --- | --- | --- | --- | --- |
| 0,816 | 3 | 0 | 18 | não se aplica |
| 0,836 | 2 | 5 | 4 | 0,415 |

## Rotas

| estrategia | entregadores | paradas | pedidos | distancia_total_km | tempo_total_min | makespan_min | tempo_medio_entrega_min | nos_expandidos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Manual: 1 entregador, ordem de chegada | 1 | 18 | 28 | 64,48 | 168,79 | 168,79 | 81,79 | 191 |
| Divisão por chegada: 3 entregadores | 3 | 18 | 28 | 67,66 | 170,90 | 64,50 | 29,29 | 191 |
| K-Means + ordem de chegada | 3 | 18 | 28 | 52,98 | 148,27 | 62,61 | 25,90 | 151 |
| K-Means + vizinho mais próximo + A* | 3 | 18 | 28 | 42,86 | 119,27 | 46,89 | 15,19 | 100 |

Redução da proposta em relação à rota manual de um entregador: distância 33,53%, tempo de frota 29,34%, makespan 72,22%, espera média 81,43%.

Redução da proposta em relação à divisão por ordem de chegada (mesma frota de 3): distância 36,65%, tempo de frota 30,21%, makespan 27,31%, espera média 48,13%.
