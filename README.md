# TP2 — Pokédex por Descrição

**BCC406 — Redes Neurais e Aprendizagem em Profundidade · Prof. Eduardo Luz · DECOM/UFOP**
**Integrantes:** Ana Paula dos Santos Tadim e Otávio Alves Gomes · **Graduação** · **Trilha B (tema livre)**

> **Escore principal:** Top-1 = **0,638 ± 0,008** nas 298 descrições de teste (CLIP ViT-B/16 + LoRA, média ± desvio-padrão dos 5 conjuntos).

---

## 1. A ideia

Nós fizemos uma **Pokédex por descrição**: a pessoa escreve como o Pokémon é, em inglês, e o modelo devolve os **5 Pokémon mais prováveis**, com a imagem de cada um.

> Entrada: *"a blue turtle with two cannons coming out of its shell"* → Saída: 1º **Blastoise**, e mais 4 palpites.

![Demo: Blastoise](imagens/demo_blastoise.png)

### Como funciona

- **CLIP:** usamos o CLIP, um modelo que coloca imagens e textos no **mesmo espaço de vetores**. Uma foto de tartaruga e a frase "a turtle" ficam perto uma da outra.
- **Protótipo:** cada Pokémon ganha um protótipo, que é a **média dos vetores das suas imagens de treino**.
- **Busca:** a descrição vira um vetor de texto, e a resposta são os protótipos mais parecidos (similaridade de cosseno).
- **Treino:** não treinamos o CLIP inteiro, só um **adaptador LoRA**, cerca de 0,3% dos parâmetros. Assim cabe no Colab.

---

## 2. O que o enunciado pedia e como cumprimos

| Exigência do TP2 | Como cumprimos | Onde |
|---|---|---|
| **O1:** Transformer como peça central | CLIP com **Vision Transformer (ViT-B/16)** | notebook 02, seções 4 e 5 |
| **O1:** mostrar que a atenção importa | a mesma solução com o CLIP **RN50** (CNN) | notebook 02, seção 6 |
| **O2:** algo treinado por nós | adaptador **LoRA** treinado com retropropagação | notebook 02, seção 5 |
| **O3/B2:** dois baselines com código oficial | **Long-CLIP** (ECCV 2024) e **BLIP-2** (ICML 2023) | notebook 03 |
| **O4/B4:** comparação justa e mesmo código de métricas | mesmos conjuntos, protótipos e funções do `tp2_utils.py` | notebook 02, seção 10 |
| **O4:** referência simples | CLIP ViT-B/16 sem treino | notebook 02, seção 4 |
| **O5:** reprodutibilidade | commit, comandos, `git diff`, log e notas salvas | notebook 03, `baselines.zip` |
| reportado no artigo × obtido por nós | baselines rodados no COCO 5k | notebook 02, seção 10 |
| **B5:** métrica principal | **Top-1**; secundárias Top-5 e erros na mesma família | todos |

---

## 3. Dados (notebook 01)

- **Imagens:** `keremberke/pokemon-classification` (Hugging Face, domínio público), com cerca de 7 mil imagens de Pokémon em estilos variados (anime, cartas, brinquedos, desenhos).
- **Limpeza:** tiramos as imagens repetidas com *hash* perceptual e ficaram **6.921 imagens de 149 Pokémon**. O Mr. Mime ficou de fora porque o nome dele no dataset (`MrMime`) não foi encontrado na PokéAPI.
- **Metadados:** pela **PokéAPI** pegamos cor, tipo, forma, habitat e **família evolutiva**.
- **Frases de treino:** geradas automaticamente a partir dos metadados, em inglês e **sem o nome** do Pokémon. Por exemplo, para o Pikachu: *"a yellow electric type pokemon"*, *"a mouse pokemon"*.
- **Divisão:** **5 conjuntos**, estratificados por Pokémon, com semente fixa (42). Em cada rodada treinamos com 4 conjuntos e validamos no 5º. Todos os resultados são **média ± desvio-padrão das 5 rodadas**.
- **Teste:** **298 descrições** (2 por Pokémon), em inglês e sem o nome, que **nunca entram no treino**. Elas foram geradas com auxílio de IA (Claude) e revisadas por nós. O arquivo é `dados/descricoes_teste.csv`.

---

## 4. Nossa solução: CLIP ViT-B/16 + LoRA (notebook 02)

- **Onde entra o LoRA:** rank 8, nas projeções `q_proj` e `v_proj` das camadas de **atenção** dos dois codificadores (imagem e texto).
- **Perda:** a perda contrastiva do CLIP. Cada lote tem **64 Pokémon diferentes**, para não aparecer "falso negativo" (duas imagens do mesmo Pokémon no mesmo lote).
- **Escolha da época:** pela validação (imagem → frases do Pokémon). O teste nunca foi usado para escolher nada.

### Curvas de treino

![Curvas de treino](imagens/curvas_treino.png)

A perda caiu de **2,9 para 1,8** e a validação subiu em todas as épocas, nos 5 conjuntos. A validação foi de **28%** (sem treino) para **55%**.

### Resultado nas 298 descrições de teste

| Modelo | Top-1 | Top-5 | Erros na mesma família |
|---|---|---|---|
| CLIP ViT-B/16 sem treino (referência) | 0,632 ± 0,012 | 0,934 ± 0,004 | 36% |
| **CLIP ViT-B/16 + LoRA (nossa solução)** | **0,638 ± 0,008** | **0,966 ± 0,005** | **44%** |

**O que concluímos:**
- **Top-1:** o LoRA quase **empatou** com o CLIP original no acerto de primeira (63,8% contra 63,2%), uma diferença menor que o desvio.
- **Top-5:** melhorou de 93,4% para **96,6%**, o maior Top-5 entre todos os modelos.
- **Erros:** quando erra, o modelo erra mais para "parentes" do Pokémon certo.

O motivo, na nossa opinião, é que as frases de treino só falam de **cor, tipo, forma e habitat**. O LoRA aprendeu a separar bem os grupos parecidos, mas detalhes como "canhões" ou "chama na cauda" vêm do que o CLIP já sabia.

---

## 5. A atenção importa? ViT × RN50 (notebook 02, seção 6)

Para comparar só o codificador de imagem, rodamos as duas versões do CLIP no mesmo esquema: imagem congelada e LoRA só no texto.

| Modelo | Top-1 | Top-5 |
|---|---|---|
| ViT-B/16 sem treino | **0,632** | **0,934** |
| RN50 sem treino | 0,472 | 0,828 |
| ViT-B/16 + LoRA só no texto | **0,562** | **0,910** |
| RN50 + LoRA só no texto | 0,515 | 0,887 |

- **O ViT ganha da CNN** nos dois casos. Sem treino, a diferença é de **16 pontos** no Top-1. No ViT, cada pedaço da imagem "conversa" com todos os outros pela atenção, desde a primeira camada.
- **Lição importante:** o LoRA **só no texto** subiu muito a validação (de 28% para 64%), mas **piorou** o Top-1 nas descrições livres (de 63% para 56%). Ele ficou "viciado" no formato das frases geradas. Por isso a nossa solução adapta **imagem e texto**, e a validação com frases geradas não é um bom indicador sozinha.

---

## 6. Mapas de calor (notebook 02, seção 7)

Comparamos cada pedaço (*patch*) da imagem com uma frase curta, para ver onde o modelo "olha".

![Mapa de calor do Pikachu](imagens/mapa_calor_pikachu.png)

Os mapas ficaram **ruidosos**: "red cheeks" não acendeu exatamente as bochechas. Isso tem explicação: o CLIP só aprende a alinhar o vetor **geral** da imagem (`[CLS]`) com o texto, e não cada pedaço. Por isso tratamos esse mapa como uma **aproximação** e uma limitação do trabalho.

---

## 7. Erros inteligentes (notebook 02, seção 8)

Medimos se, quando erra, o modelo escolhe um Pokémon da **mesma família evolutiva**:
- **Validação:** **47%** dos erros caíram na mesma família, contra apenas **0,8%** se fosse ao acaso.
- **Teste:** 44% dos erros da nossa solução são na mesma família.
- **Confusões mais comuns:** Voltorb ↔ Electrode, Ekans ↔ Arbok, Ponyta ↔ Rapidash. São evoluções muito parecidas.

Um exemplo da demo: *"a small yellow mouse with red cheeks"* deu **Raticate** (também um rato) em 1º, e o **Pikachu** veio em 2º.

![Erro inteligente: Pikachu e Raticate](imagens/erro_pikachu_raticate.png)

---

## 8. Demo e testes registrados (notebook 02, seção 9)

Cada teste da demo fica salvo em `dados/testes_registrados.csv`, com data e hora, descrição, Pokémon esperado, os 5 palpites e se acertou. O palpite certo aparece em verde.

![Demo: Gengar](imagens/demo_gengar.png)

- **Resultado:** nos 12 testes preparados, o modelo acertou **7 de primeira** e **10 entre os 5 primeiros**.
- **Acertos fortes:** Onix (100%), Psyduck (94%), Charmander (75%), Gengar (51%).
- **Erros:** Bulbasaur → Ivysaur (a evolução dele) e Eevee → Arcanine.

---

## 9. Comparação com o estado da arte (notebooks 02 e 03)

Os baselines rodaram **sem treino**, com o código e os pesos oficiais, nos **mesmos 5 conjuntos**, com os mesmos protótipos e o mesmo código de métricas.

![Comparação final](imagens/comparacao_final.png)

| Modelo | Top-1 | Top-5 | Erros na mesma família | Tempo para gerar os vetores das 6.921 imagens (T4) |
|---|---|---|---|---|
| CLIP ViT-B/16 sem treino | 0,632 ± 0,012 | 0,934 ± 0,004 | 36% | ~30 s |
| **CLIP ViT-B/16 + LoRA (nossa)** | 0,638 ± 0,008 | **0,966 ± 0,005** | **44%** | ~30 s |
| Long-CLIP-B (ECCV 2024) | 0,640 ± 0,017 | 0,926 ± 0,003 | 37% | 29 s |
| BLIP-2 (ICML 2023) | **0,689 ± 0,011** | 0,960 ± 0,002 | 40% | **800 s** |

**O que concluímos:**
- **Top-1:** o **BLIP-2 foi o melhor** (68,9%). Mas ele é bem maior: o codificador de imagem dele é um ViT-g, com cerca de 1 bilhão de parâmetros, e levou **13 minutos** para gerar os vetores das imagens, contra uns 30 segundos do nosso.
- **Top-5:** a **nossa solução foi a melhor** (96,6%) e é a que mais erra para Pokémon parecidos (44%).
- **Long-CLIP:** ficou empatado com a nossa no Top-1. Ele usa o mesmo tamanho de modelo (ViT-B/16).

### Conferimos se rodamos os baselines certo (COCO 5k)

Os artigos não testam Pokémon, então rodamos os dois baselines também no **COCO 5k**, o benchmark dos artigos (Recall@1):

| Modelo | Métrica | Reportado no artigo | Obtido por nós |
|---|---|---|---|
| Long-CLIP-B | imagem→texto R@1 | 57,6 | **56,9** |
| Long-CLIP-B | texto→imagem R@1 | 40,4 | **40,9** |
| BLIP-2 | imagem→texto R@1 | 85,4 | 75,2 |
| BLIP-2 | texto→imagem R@1 | 68,3 | 63,1 |

- **Long-CLIP:** praticamente igual ao artigo.
- **BLIP-2:** deu menos porque o artigo usa uma segunda etapa de **reordenamento (ITM)**, que nós não usamos.

### Diferenças de configuração (declaradas)

- **Sem treino:** Long-CLIP e BLIP-2 entram **zero-shot**. Só a nossa solução foi treinada nos dados de Pokémon.
- **BLIP-2:**
  - usamos os pesos oficiais pela biblioteca `transformers`, porque o código oficial (LAVIS) não instala no Colab atual;
  - usamos só a similaridade (ITC), sem o reordenamento ITM.
- **COCO:** o artigo do Long-CLIP usa o COCO 2017 val (5 mil imagens); nós usamos o COCO 5k do split Karpathy.
- **Resolução:** 224×224 em todos os modelos.

---

## 10. Limitações e próximos passos

- **Frases de treino simples:** elas só falam de cor, tipo, forma e habitat. Frases mais ricas (partes do corpo, objetos) devem ajudar o Top-1.
- **Descrições de teste:** foram geradas com auxílio de IA e revisadas por nós. Descrições escritas por mais pessoas deixariam o teste mais variado.
- **Mapas de calor:** são aproximados, porque os *patches* do CLIP não são treinados para combinar com texto.
- **Testar mais:** mais épocas (a validação ainda subia na época 5) e um LoRA também nas camadas MLP.

---

## 11. Arquivos e como rodar

| Arquivo | O que faz |
|---|---|
| `tp2_utils.py` | dados, protótipos e **métricas**, iguais para todos os modelos |
| `tp2_01_dados.ipynb` | imagens, PokéAPI, frases de treino, 5 conjuntos e planilha de teste |
| `tp2_02_modelos_analise.ipynb` | **notebook de entrega**: solução, ViT × RN50, mapas, erros, demo e tabela final |
| `tp2_03_baselines.ipynb` | Long-CLIP e BLIP-2, conferência no COCO e pacote `-baselines.zip` |

**Ordem de execução** (Colab, GPU T4; o `tp2_utils.py` precisa estar em `MyDrive/TP2/`):
1. Rode o 01.
2. Coloque o `descricoes_teste.csv` em `MyDrive/TP2/dados/`.
3. Rode o 02.
4. Rode o 03.
5. Rode de novo a seção 10 do 02.

**Divisão das contribuições:**
- **[Integrante A]:** dados, frases, LoRA, ViT × RN50 e mapas de calor.
- **[Integrante B]:** baselines, reprodutibilidade e código de avaliação.
- **Juntas:** descrições de teste, análise e slides.
