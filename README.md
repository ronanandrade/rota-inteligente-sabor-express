# Rota Inteligente: Otimização de Entregas com Algoritmos de IA

Trabalho da disciplina **Artificial Intelligence Fundamentals** (8,0 pontos).

A Sabor Express é uma empresa fictícia de delivery de comida. No horário de pico do almoço os motoboys saem da cozinha e escolhem o caminho de cabeça, sem mapa nem agrupamento dos pedidos. A gente modelou o centro da cidade como um grafo, comparou algoritmos de busca e usou agrupamento para dividir a leva entre três entregadores.

A cidade se chama Aurélia e **não existe**. Os nomes de bairros e ruas são comuns no Brasil, mas as coordenadas foram inventadas. Tudo é gerado com a semente 42, então os números deste texto batem com os arquivos de `outputs/`.

## 1. Problema, desafio e objetivos

No almoço e no jantar a Sabor Express atrasa. O entregador roda mais do que precisaria, gasta combustível e o cliente espera. Hoje a ordem das entregas é a ordem em que os pedidos entram, e o caminho entre dois bairros fica por conta da experiência de quem está na moto.

O desafio é sugerir rotas com algoritmos clássicos de IA, em dois níveis:

1. **Dentro da cidade:** dado um bairro de origem e um de destino, achar um caminho curto na malha de ruas.
2. **Na leva de pedidos:** quando chegam muitos pedidos ao mesmo tempo, juntar as entregas próximas para cada motoboy não atravessar a cidade inteira.

Objetivos que usamos para fechar o trabalho:

- representar o centro como grafo, com distância e tempo em cada rua;
- implementar A* (obrigatório) e comparar com Dijkstra, BFS e DFS;
- agrupar as paradas do pico com K-Means e comparar com DBSCAN;
- montar a rota de cada entregador (vizinho mais próximo + A* entre as paradas);
- medir distância, tempo, nós expandidos, tempo de CPU e qualidade dos grupos, sempre contra uma linha de base manual.

## 2. Abordagem

O experimento tem cinco passos. O código segue essa mesma ordem em `src/main.py`.

1. **Mapa.** Uma grade de 6 por 6 bairros, com um pequeno deslocamento aleatório para a figura não ficar rígida demais. São 36 nós. Cada nó liga com o vizinho de cima, de baixo, da esquerda e da direita: 60 ruas. Duas vias são avenida e se cruzam na cozinha: a Avenida Central (leste–oeste) e a Avenida Brasil (norte–sul). A cozinha da Sabor Express fica nesse cruzamento.
2. **Pesos.** Cada rua tem distância e tempo. A distância é a linha reta entre os bairros multiplicada por um fator maior que 1, porque a rua real não é reta. Na avenida o fator fica entre 1,04 e 1,12 e a velocidade sai entre 36 e 42 km/h. Na rua local o fator fica entre 1,22 e 1,40 e a velocidade sai entre 15 e 20 km/h, que é o trânsito de pico. O tempo da aresta é `distância / velocidade`. A maior velocidade que apareceu no mapa foi **41,38 km/h**.
3. **Busca.** Rodamos A*, Dijkstra, BFS e DFS em 43 pares: da cozinha até cada um dos outros 35 bairros, mais 8 pares sorteados entre bairros. O critério principal é o tempo. Também rodamos A* e Dijkstra pela distância, para ver quando o caminho mais rápido deixa de ser o mais curto.
4. **Agrupamento.** A leva de teste tem **28 pedidos**, das 11:15 às 12:32, em **18 paradas** (alguns bairros pedem mais de uma vez). O K-Means separa essas 18 paradas em 3 grupos, um por entregador. O peso de cada parada é a quantidade de pedidos. O DBSCAN entra só como comparação.
5. **Rota.** Dentro do grupo, o vizinho mais próximo escolhe a próxima parada pelo tempo do A*. Em seguida o A* devolve o caminho de rua entre uma parada e a seguinte. A rota começa e termina na cozinha. Os três motoboys saem juntos quando a leva fecha. O tempo até a entrega é contado a partir dessa saída. A volta para a base entra na distância, no tempo total e no makespan, mas não na média de espera do cliente.

A comparação isola o efeito da ordem e do agrupamento: **todo trecho, inclusive na rota manual, usa o melhor caminho de rua**. O ganho que medimos não é “achar a rua certa entre dois pontos”. É parar de atender a cidade inteira na ordem em que o telefone tocou.

As quatro estratégias são:

| Estratégia | O que faz |
| --- | --- |
| Manual | 1 entregador, paradas na ordem de chegada dos pedidos |
| Chegada | 3 entregadores, a lista de chegada cortada em três blocos, sem olhar o mapa |
| KM + ordem | K-Means, mas dentro do grupo a ordem continua sendo a de chegada |
| Proposta | K-Means + vizinho mais próximo + A* entre as paradas |

As buscas foram escritas por nós, sem NetworkX, para o A* ficar visível no código. O K-Means e o DBSCAN vêm do scikit-learn.

## 3. Algoritmos

### 3.1 Grafo

O grafo é não direcionado. Cada aresta guarda `distancia_km`, `tempo_min`, `velocidade_kmh` e o tipo (`avenida` ou `rua`). A cozinha é o único nó com tipo `deposito`.

### 3.2 A*

O A* escolhe o próximo nó pela função

`f(n) = g(n) + h(n)`.

`g(n)` é o custo já gasto desde a origem até `n`. `h(n)` estima o que ainda falta até o destino. Sem uma estimativa boa, o A* vira Dijkstra.

Usamos duas heurísticas, uma para cada critério:

- **Tempo (minutos):** `h(n) = distância_euclidiana(n, destino) / v_max × 60`
- **Distância (km):** `h(n) = distância_euclidiana(n, destino)`

`v_max` é a maior velocidade que existe no próprio mapa (41,38 km/h), não um número chutado.

**Por que essa heurística é admissível.** Uma heurística é admissível quando nunca supera o custo real do melhor caminho. Para o tempo, qualquer rua é pelo menos tão longa quanto a linha reta e nenhuma é mais rápida que `v_max`. Então o tempo de qualquer caminho é pelo menos o tempo da linha reta nessa velocidade máxima. A mesma ideia vale para a distância: nenhuma aresta é mais curta que a linha reta, porque o fator de rua é maior que 1. Nos 43 pares de teste, a menor folga `custo_ótimo − h(origem)` foi **0,159 min**. Folga negativa teria sido um erro. Não apareceu.

A heurística também é consistente (obedece à desigualdade triangular). Com isso, a primeira vez que o A* expande um nó o custo `g` já é o ótimo, e cada nó entra no conjunto fechado no máximo uma vez. O custo do A* tem de coincidir com o do Dijkstra. Nos testes, coincide.

### 3.3 Dijkstra

É o A* com `h(n) = 0`. Continua ótimo, mas expande todo nó cujo custo seja menor que o custo do destino. Serve de referência: se o A* divergir dele, a heurística está errada.

### 3.4 BFS

A busca em largura ignora distância e tempo. Ela devolve o caminho com menos ruas (menos saltos). Na nossa grade isso é a distância de Manhattan. É barata e, quando as quadras são parecidas, chega perto do ótimo. Não é garantia. Uma avenida rápida pode compensar uma quadra a mais, e a BFS não olha isso.

### 3.5 DFS

A busca em profundidade devolve o primeiro caminho que encontra. A ordem dos vizinhos é alfabética, então o resultado é estável, mas não é curto. Ela entra no trabalho para mostrar o que acontece quando a busca não tem custo nem heurística. No mapa ela anda pela grade quase inteira antes de chegar no destino.

### 3.6 K-Means

O K-Means reparte os pontos em `k` grupos e empurra cada centróide para o meio do seu grupo, minimizando a inércia (soma das distâncias ao quadrado até o centróide). Fixamos **k = 3** porque a Sabor Express tem três motoboys no pico. O número de pedidos da parada entra como peso: um bairro com três marmitas puxa o centróide mais do que um bairro com um suco.

A silhueta mede se os pontos ficaram no grupo certo (perto dos colegas e longe dos outros grupos). Vai de −1 a 1. Também calculamos inércia e silhueta para k de 2 a 8. O k da maior silhueta não manda na decisão: a frota é que manda. Se a silhueta de outro k ficar melhor, isso aparece na discussão, não escondido.

### 3.7 DBSCAN

O DBSCAN agrupa por densidade. Dois parâmetros: `eps` (raio) e `min_samples` (mínimo de pontos para formar grupo). Não pede o número de grupos e pode marcar ponto isolado como ruído. Isso é útil para achar bolsões, e ruim quando a gente já sabe quantos entregadores tem. O `eps` saiu da distância de cada parada até a vizinha mais próxima: um teste com a mediana e `min_samples = 3`, outro com o percentil 80 e `min_samples = 2`.

### 3.8 Vizinho mais próximo

Ordenar as paradas de um grupo é um caixeiro-viajante pequeno. O vizinho mais próximo é uma heurística gulosa: a partir de onde o motoboy está, a próxima parada é a de menor tempo de A*. Não promete a ordem ótima. Para 4 a 8 paradas ela já corta bastante zigue-zague, e a escala ainda cabe numa comparação com um modelo exato (é uma das melhorias que deixamos para depois).

## 4. Diagrama do grafo

O desenho abaixo é gerado por `src/visualizacao.py` a partir dos CSVs. A avenida está em traço escuro. A estrela é a cozinha.

![Grafo do centro de Aurélia](outputs/grafo_cidade.png)

A cozinha (estrela) fica no cruzamento das duas avenidas. Os quadrados são praças, os triângulos são pontos de referência (mercado e estação) e os círculos são bairros. Cada elo é uma rua com distância e tempo. O retângulo útil do mapa tem cerca de 4 km de lado.

## 5. Resultados

Os números vêm da execução registrada em `outputs/`. Distância, tempo de rota, nós expandidos e métricas de cluster são determinísticos com a semente 42. O tempo de CPU é a mediana de 12 repetições e pode variar um pouco de máquina para máquina. No nosso grafo ele fica na casa do centésimo de milissegundo, então a comparação de eficiência que importa é a de **nós expandidos**.

### 5.1 Busca entre bairros

Média nos 43 pares. A* e Dijkstra minimizam tempo. BFS e DFS não usam peso; o tempo da tabela é o tempo do caminho que eles entregaram.

| Algoritmo | Tempo médio (min) | Distância média (km) | Saltos | Nós expandidos | CPU (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A* | 7,194 | 3,124 | 3,19 | 10,56 | 0,0182 |
| Dijkstra | 7,194 | 3,124 | 3,19 | 18,98 | 0,0221 |
| BFS | 8,264 | 3,250 | 3,19 | 19,19 | 0,0051 |
| DFS | 62,800 | 20,339 | 19,00 | 20,07 | 0,0111 |

![Comparação das buscas](outputs/comparacao_busca.png)

O A* acerta o mesmo tempo do Dijkstra e expande **44% menos nós** (10,56 contra 18,98). A BFS fica só 1,07 min acima do ótimo, em média, porque na grade o menor número de quadras já é um bom caminho. A DFS não: o caminho dela leva em média **8,7 vezes** o tempo ótimo (62,80 min contra 7,19 min) e anda 20,3 km para cobrir um deslocamento que o A* faz em 3,1 km.

A BFS é a mais rápida no relógio. Ela não ordena fila de prioridade. Com 36 nós isso não decide nada na operação. O que decide é a qualidade do caminho, e aí a DFS perde feio e a BFS ainda deixa tempo na mesa.

Em **8 dos 43 pares (18,6%)** o caminho de menor tempo não é o de menor distância. Na média de todos os pares, aceitar esse desvio acrescenta 0,014 km e economiza 0,119 min. A média é pequena porque na maioria dos pares os dois critérios coincidem. O caso em que eles divergem fica mais claro no exemplo abaixo.

#### Exemplo: cozinha até Barra Funda

Barra Funda é o bairro mais demorado a partir da cozinha. Os quatro desenhos usam o critério de tempo, menos a DFS e a BFS, que não têm critério.

![Caminhos até Barra Funda](outputs/exemplo_busca.png)

| Algoritmo | Tempo (min) | Distância (km) | Saltos | Nós expandidos |
| --- | ---: | ---: | ---: | ---: |
| A* (tempo) | 15,472 | 6,068 | 6 | 31 |
| Dijkstra (tempo) | 15,472 | 6,068 | 6 | 36 |
| BFS | 15,472 | 6,068 | 6 | 36 |
| DFS | 103,309 | 32,320 | 30 | 31 |
| A* (distância) | 16,083 | 5,944 | 6 | 19 |

O caminho mais rápido sai pela Avenida Central para o oeste e sobe pelo lado da República:

Cozinha Central → Praça da Sé → Mercado Municipal → Vila Esperança → República → Canindé → Barra Funda.

O caminho mais curto sobe pela Avenida Brasil e atravessa o norte:

Cozinha Central → Rua do Comércio → Estação Central → Vila Buarque → Campos Elíseos → Higienópolis → Barra Funda.

O segundo anda **0,124 km a menos** (5,944 km contra 6,068 km) e leva **0,61 min a mais** (16,083 min contra 15,472 min). Neste par a BFS coincidiu com o ótimo de tempo. A DFS não: 30 ruas, 32,32 km e 103,31 min para o mesmo destino. O A* de tempo expandiu 31 nós; o Dijkstra expandiu os 36. No critério distância o A* expandiu 19.

### 5.2 Agrupamento das 18 paradas

![Grupos do K-Means](outputs/mapa_clusters.png)

Com k = 3 a inércia foi **34,215** e a silhueta **0,370**.

| Entregador | Paradas | Pedidos | Onde fica |
| --- | ---: | ---: | --- |
| 1 | 4 | 7 | faixa sul (Santa Luzia, Aclimação, Vila Mariana, Mooca) |
| 2 | 8 | 12 | norte e leste |
| 3 | 6 | 9 | oeste, encostado na cozinha |

A silhueta 0,37 é moderada. Grupo muito separado ficaria perto de 1. O centro de Aurélia é uma grade contínua, sem um rio no meio, então os grupos encostam um no outro. Ainda assim cada motoboy fica com um lado da cidade.

![Inércia e silhueta por k](outputs/qualidade_clusters.png)

| k | Inércia | Silhueta |
| ---: | ---: | ---: |
| 2 | 58,455 | 0,358 |
| 3 | 34,215 | 0,370 |
| 4 | 22,686 | 0,311 |
| 5 | 15,514 | 0,340 |
| 6 | 11,131 | 0,386 |
| 7 | 8,447 | 0,356 |
| 8 | 6,031 | 0,336 |

A inércia cai forte de k = 2 para k = 3 (58,5 para 34,2) e depois a queda desacelera. A maior silhueta no intervalo foi k = 6 (0,386), só um pouco acima de k = 3. Não temos seis motoboys. Ficar com k = 3 é uma decisão operacional, e a curva mostra que ela não é arbitrária: é o primeiro k em que a inércia já quebrou.

O DBSCAN, no mesmo conjunto de paradas, não resolve a divisão da frota:

| eps (km) | min_samples | Grupos | Ruído | Silhueta |
| ---: | ---: | ---: | ---: | ---: |
| 0,816 | 3 | 0 | 18 | não se aplica |
| 0,836 | 2 | 5 | 4 | 0,415 |

![DBSCAN nas paradas](outputs/mapa_dbscan.png)

Com o raio na mediana da distância até o vizinho, **nenhuma** parada forma grupo: as 18 viram ruído. Afrouxando um pouco o raio aparecem 5 grupos e 4 pontos soltos. A silhueta desses 5 (0,415) é até maior que a do K-Means, mas sobram bairros sem entregador e o número de grupos não é o número de motos. O artigo do Medium que citamos no fim teve um resultado parecido: DBSCAN é sensível ao `eps` e, numa nuvem sem um bloco denso óbvio, ou marca tudo como ruído ou não respeita a frota. Para a Sabor Express o K-Means é a ferramenta certa.

### 5.3 Rotas da leva

![Comparação das estratégias](outputs/comparacao_rotas.png)

| Estratégia | Distância (km) | Tempo da frota (min) | Makespan (min) | Espera média (min) | Nós expandidos |
| --- | ---: | ---: | ---: | ---: | ---: |
| Manual: 1 entregador, ordem de chegada | 64,48 | 168,79 | 168,79 | 81,79 | 191 |
| Divisão por chegada: 3 entregadores | 67,66 | 170,90 | 64,50 | 29,29 | 191 |
| K-Means + ordem de chegada | 52,98 | 148,27 | 62,61 | 25,90 | 151 |
| K-Means + vizinho mais próximo + A* | 42,86 | 119,27 | 46,89 | 15,19 | 100 |

O makespan é o tempo do entregador que termina por último, já de volta na cozinha. A espera média é a média dos tempos de chegada em cada parada, contados da saída.

Contra a rota manual de um entregador, a proposta reduz:

- distância total em **33,5%** (64,48 km para 42,86 km);
- tempo somado da frota em **29,3%** (168,79 min para 119,27 min);
- makespan em **72,2%** (168,79 min para 46,89 min);
- espera média em **81,4%** (81,79 min para 15,19 min).

Parte grande do makespan e da espera vem de ter três motos em vez de uma. Por isso a comparação justa de roteirização é contra a divisão por chegada, que também usa três entregadores:

- distância **36,7%** menor (67,66 km para 42,86 km);
- tempo da frota **30,2%** menor (170,90 min para 119,27 min);
- makespan **27,3%** menor (64,50 min para 46,89 min);
- espera média **48,1%** menor (29,29 min para 15,19 min).

Dá para separar o efeito dos dois algoritmos, porque as linhas do meio existem:

- Só o K-Means, ainda com a ordem de chegada dentro do grupo, já corta a distância da divisão por chegada de 67,66 km para 52,98 km (**21,7%**). O makespan quase não muda (64,50 para 62,61), porque o grupo do norte continua grande e a ordem interna continua ruim.
- O vizinho mais próximo, em cima desses grupos, corta mais **19,1%** da distância (52,98 para 42,86) e **25,1%** do makespan (62,61 para 46,89). A espera média cai **41,3%** (25,90 para 15,19).

Repartir três pessoas sem olhar o mapa não economiza quilômetro: a divisão por chegada anda **mais** que o entregador único (67,66 km contra 64,48 km), porque cada um volta para a cozinha depois de um bloco espalhado. O que ela melhora é o relógio do cliente. O mapa é que passa a economizar quilômetro.

![Rotas dos três entregadores](outputs/rotas_entregadores.png)

| Entregador | Paradas | Pedidos | km | min | Ordem (vizinho mais próximo) |
| --- | ---: | ---: | ---: | ---: | --- |
| 1 | 4 | 7 | 10,31 | 27,29 | Santa Luzia → Vila Mariana → Mooca → Aclimação |
| 2 | 8 | 12 | 16,32 | 46,89 | Estação Central → Bela Vista → Santana → Campos Elíseos → Santa Ifigênia → Bairro Alto → Santa Cecília → Consolação |
| 3 | 6 | 9 | 16,22 | 45,09 | Praça da Sé → Mercado Municipal → Largo do Rosário → República → Canindé → Cambuci |

O número em cada parada, na figura, é essa ordem. O entregador 2 segura o makespan (46,89 min). O entregador 1 acaba em 27,29 min e ficaria ocioso. O K-Means olha geografia, não carga. Voltamos nisso nas limitações.

No grupo sul, trocar a ordem de chegada pela do vizinho mais próximo não mudou o custo (os dois percursos passam pelas mesmas quadras). Nos grupos norte e oeste, mudou: o entregador 2 saiu de 62,61 min e 20,80 km para 46,89 min e 16,32 km.

## 6. Eficiência

No nível da busca, o A* é o algoritmo que a gente usaria em produção entre estes quatro. Ele garante o mesmo tempo mínimo do Dijkstra e visita menos nós. A heurística é barata (uma distância euclidiana) e, neste mapa, corta quase metade das expansões.

No nível da rota, o conjunto K-Means + vizinho mais próximo + A* é o melhor dos quatro cenários em distância, tempo de frota, makespan e espera. Também é o que menos expande nós na hora de materializar os trechos (100, contra 191 da rota manual), porque os trechos ficaram curtos.

O tempo de CPU não separa bem os algoritmos aqui. Uma busca no grafo de 36 nós dura cerca de 0,02 ms. Dá para recalcular a rota da leva inteira muitas vezes por segundo. O gargalo deste protótipo não é processamento. É o modelo: mapa parado, sem trânsito e sem a ordem ótima do caixeiro-viajante.

## 7. Limitações e o que faríamos depois

O protótipo responde ao enunciado, e estes pontos continuam de fora:

- **Trânsito em tempo real.** O peso da rua é fixo, sorteado uma vez. Um acidente na Avenida Brasil não muda nada. O ORION, da UPS, recalcula com telemetria e tráfego. Dá para plugar um tempo novo na aresta e rodar o A* de novo. Como a busca é barata, o difícil é o dado, não o algoritmo.
- **Rua de mão única e retorno.** O grafo não tem sentido. No centro isso importa. Virar o grafo direcionado não muda o A*: a heurística continua admissível se a velocidade máxima for respeitada.
- **Tempo parado no cliente.** Cada entrega consome uns minutos de escada e de pagamento. Esse tempo não muda a ordem se for igual para todo mundo, mas muda o makespan e a comparação com a jornada real.
- **Carga desbalanceada.** O entregador 2 fica com 8 paradas e 12 pedidos; o entregador 1 fica com 4 paradas e 7 pedidos. O K-Means não sabe que os dois têm a mesma jornada.
- **Vizinho mais próximo não é a ordem ótima.** Para 8 paradas ainda dá para resolver o problema de roteamento de verdade.
- **DBSCAN não substitui a frota.** Mostrou grupos, e também mostrou ruído e um k que a gente não escolhe.
- **Pedidos ao vivo.** Tratamos a leva como um lote que fecha às 12:32. Na loja o pedido chega enquanto a moto já saiu.

Melhorias que conversam com o material da disciplina e com os casos que lemos:

- **VRP e programação linear inteira mista (MILP).** Com 18 paradas e 3 veículos, um solver exato aguenta. Dá para colocar capacidade do baú, tempo máximo de rota e equilíbrio de carga, que é o que o K-Means não faz. O estudo de clustering + MILP do Medium segue exatamente esse desenho: agrupa e depois otimiza cada grupo. O nosso vizinho mais próximo seria a solução inicial, ou sairia de cena.
- **Algoritmos genéticos.** Se a operação crescer para dezenas de motos, o MILP deixa de responder no tempo do almoço. Uma população de rotas, com cruzamento e mutação, busca uma ordem boa sem listar todas as permutações. É a família de heurística que o ORION também usa para o caixeiro-viajante em escala grande.
- **Aprendizado por reforço.** Um agente pode aprender a política “qual parada atendo agora” com o histórico da Sabor Express, e se adaptar quando o pedido chega no meio do caminho. O artigo de route optimization do ResearchGate discute essa linha, junto com redes neurais e algoritmos genéticos, para roteamento que muda com o trânsito.
- **Redes bayesianas.** O tempo da Avenida Central não é um número só. Ele depende de hora, chuva e do que aconteceu na rua de cima. Uma rede bayesiana representa essa dependência e devolve uma distribuição, não um chute. O peso da aresta no A* pode passar a ser o tempo esperado, ou um percentil alto quando a gente quer prometer prazo com menos risco de atraso.

## 8. Referências

DIJKSTRA, E. W. A note on two problems in connexion with graphs. *Numerische Mathematik*, v. 1, p. 269–271, 1959.

HART, P. E.; NILSSON, N. J.; RAPHAEL, B. A formal basis for the heuristic determination of minimum cost paths. *IEEE Transactions on Systems Science and Cybernetics*, v. 4, n. 2, p. 100–107, 1968.

KARDINAL. *Route Optimization for Fresh Product Delivery*. Case study, 2021. Disponível em: <https://kardinal.ai/wp-content/uploads/2021/04/Fresh-Product-Delivery.pdf>. Acesso em: 1 dez. 2026.

MEDIUM. *Optimizing Logistics: A Case Study on Clustering and MILP for Delivery Route Optimization*. Disponível em: <https://medium.com/@KingHenryMorgansDiary/optimizing-logistics-a-case-study-on-clustering-and-milp-for-delivery-route-optimization-f47fed709ad2>. Acesso em: 1 dez. 2026.

PAUL, J.; ALLI, O. D.; ADEGBOLA, J. O. *AI-Powered Route Optimization Reducing Costs and Improving Delivery Efficiency*. ResearchGate, mar. 2025. Disponível em: <https://www.researchgate.net/publication/389987796_AI-Powered_Route_Optimization_Reducing_Costs_and_Improving_Delivery_Efficiency>. Acesso em: 1 dez. 2026.

PEDREGOSA, F. et al. Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, v. 12, p. 2825–2830, 2011.

WOHLSEN, M. The Astronomical Math Behind UPS’ New Tool to Deliver Packages Faster. *Wired*, 13 jun. 2013. Disponível em: <https://www.wired.com/2013/06/ups-astronomical-math/>. Acesso em: 1 dez. 2026.

O texto da Wired descreve o ORION (On-Road Integrated Optimization and Navigation): heurísticas para o caixeiro-viajante, com a conta de que uma milha a mais por motorista, por dia, custa cerca de US$ 30 milhões por ano. O case da Kardinal, de entrega de produto fresco em Paris, mostra otimização contínua de rota e de território. Usamos os dois como horizonte, não como algo que este protótipo já faz.

## 9. Como executar

Python 3.10 ou mais novo. Na raiz do repositório:

```bash
pip install -r requirements.txt
python src/main.py
```

Se o comando `python` não existir na máquina, troque por `python3`.

Isso lê `data/`, roda as buscas, o agrupamento e as rotas, e regrava as figuras e as tabelas em `outputs/`. Os CSVs do mapa já vêm no repositório. Para gerá-los de novo com a mesma semente:

```bash
python src/gerar_cidade.py
```

Testes (grafo pequeno, admissibilidade da heurística, grade e rota):

```bash
python -m unittest discover -s tests -v
```

Dependências, todas leves: `numpy`, `pandas`, `matplotlib`, `scikit-learn`. Não precisa de NetworkX.

### Estrutura

```text
data/nos.csv                  bairros, tipo e coordenadas em km
data/arestas.csv              ruas, distância, tempo e velocidade
data/pedidos.csv              28 pedidos do almoço
src/gerar_cidade.py           gera os CSV com a semente 42
src/grafo.py                  modelo do grafo e heurística
src/busca.py                  A*, Dijkstra, BFS e DFS
src/agrupamento.py            K-Means, curva de k e DBSCAN
src/rotas.py                  ordem das paradas e A* entre elas
src/avaliacao.py              métricas e pares de teste
src/visualizacao.py           figuras
src/main.py                   entrada
tests/test_algoritmos.py      testes
outputs/                      PNG, CSV e resultados.md desta execução
```

## 10. Vídeo

Vídeo pitch (YouTube, até 4 minutos): https://www.youtube.com/watch?v=COLOQUE_O_LINK_AQUI
