"""
tp2_utils.py — funções que usamos nos três notebooks do TP2 (BCC406, Trilha B: Pokédex por descrição).

Colocamos aqui tudo o que precisa ser IGUAL para todos os modelos (requisito B4 do enunciado):
carregar os dados, montar os protótipos e calcular as métricas. Assim a nossa solução e os
baselines são avaliados exatamente pelo mesmo código.

Este arquivo precisa ficar em  MyDrive/TP2/  (mesma pasta dos notebooks).
"""
import json
import textwrap
import zipfile
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import torch
import torch.nn.functional as F
from PIL import Image

DRIVE = Path('/content/drive/MyDrive/TP2')          # pasta do projeto no Drive
DADOS = DRIVE / 'dados'                             # tudo o que a Parte 1 gera fica aqui
RAIZ_IMGS = Path('/content/keremberke')             # imagens no disco do Colab (ler do Drive é lento)
REPO_IMGS = 'keremberke/pokemon-classification'
EXT = {'.jpg', '.jpeg', '.png', '.webp'}

# 5 descrições só para ver se o código está funcionando (NÃO é o nosso teste oficial)
RAPIDO = [
    ('Blastoise', 'a blue turtle with two cannons coming out of its shell'),
    ('Pikachu', 'a small yellow mouse with red cheeks and a lightning shaped tail'),
    ('Charizard', 'an orange dragon with wings and a flame on the tip of its tail'),
    ('Gengar', 'a purple ghost with a wide grin and red eyes'),
    ('Snorlax', 'a huge sleepy dark creature with a cream colored belly'),
]


# ---------------------------------------------------------------------------
# Dados
# ---------------------------------------------------------------------------

def baixar_imagens(raiz=RAIZ_IMGS):
    """Baixa e extrai os .zip do keremberke/pokemon-classification (versão completa).

    O dataset usa um script de carregamento que o `datasets` 4.x não aceita mais,
    então baixamos os zips direto do repositório. A lista volta ORDENADA, então
    a ordem das imagens é sempre a mesma.
    """
    from huggingface_hub import hf_hub_download, list_repo_files
    zips = [f for f in list_repo_files(REPO_IMGS, repo_type='dataset')
            if f.endswith('.zip') and 'mini' not in f.lower()]
    if not zips:
        raise RuntimeError(f'nenhum .zip encontrado em {REPO_IMGS}')
    for f in zips:
        destino = raiz / Path(f).stem
        if not destino.exists():
            zipfile.ZipFile(hf_hub_download(REPO_IMGS, f, repo_type='dataset')).extractall(destino)
    return sorted(p for p in raiz.rglob('*') if p.suffix.lower() in EXT)


def carregar(dados=DADOS):
    """Lê tudo o que a Parte 1 gerou e devolve um objeto D com os dados prontos."""
    originais = baixar_imagens()
    df = pd.read_csv(dados / 'imagens_folds.csv')
    if 'arquivo' in df.columns:
        df['caminho'] = [str(RAIZ_IMGS / a) for a in df.arquivo]
    else:
        # CSV da primeira versão da Parte 1: as imagens eram numeradas pela posição na lista ordenada
        df['caminho'] = [str(originais[int(Path(p).stem)]) for p in df.caminho]
    # conferência: cada imagem tem que estar na pasta do Pokémon da linha
    errados = int((df.caminho.map(lambda p: Path(p).parent.name) != df.classe).sum())
    assert errados == 0, f'{errados} imagens não batem com o Pokémon da linha'

    meta = json.loads((dados / 'pokeapi.json').read_text())
    frases = json.loads((dados / 'frases_treino.json').read_text())
    classes = sorted(df.classe.unique())
    idx = {c: i for i, c in enumerate(classes)}
    df['y'] = df.classe.map(idx)
    familia = np.array([meta[c]['familia'] for c in classes])

    teste = None
    arq = dados / 'descricoes_teste.csv'
    if arq.exists():
        teste = pd.read_csv(arq).dropna(subset=['descricao_en'])
        teste = teste[teste.descricao_en.astype(str).str.strip() != ''].reset_index(drop=True)
        fora = sorted(set(teste.pokemon) - set(classes))
        assert not fora, f'nomes que não existem nas classes: {fora}'
        teste['y'] = teste.pokemon.map(idx)

    rapido = pd.DataFrame(RAPIDO, columns=['pokemon', 'descricao_en'])
    rapido = rapido[rapido.pokemon.isin(classes)].reset_index(drop=True)
    rapido['y'] = rapido.pokemon.map(idx)

    print(f'{len(df)} imagens | {len(classes)} Pokémon | {df.fold.nunique()} conjuntos | '
          f'{0 if teste is None else len(teste)} descrições de teste')
    if teste is None:
        print('AVISO: descricoes_teste.csv ainda não existe; só a validação e o teste rápido serão calculados.')
    return SimpleNamespace(df=df, meta=meta, frases=frases, classes=classes, idx=idx, C=len(classes),
                           familia=familia, teste=teste, rapido=rapido, dados=dados)


# ---------------------------------------------------------------------------
# Protótipos e métricas (o mesmo código para todos os modelos)
# ---------------------------------------------------------------------------

def prototipos(emb, y, C):
    """Protótipo = média dos vetores de cada Pokémon, normalizada. emb: (N, d) ou (N, q, d)."""
    emb = emb.float()
    P = torch.zeros((C,) + tuple(emb.shape[1:]))
    P.index_add_(0, torch.as_tensor(np.asarray(y)), emb)
    return F.normalize(P, dim=-1)


def frases_achatadas(D):
    """Todas as frases de treino numa lista só, e o índice do Pokémon de cada uma."""
    todas, dono = [], []
    for c in D.classes:
        todas += D.frases[c]
        dono += [D.idx[c]] * len(D.frases[c])
    return todas, dono


def prototipos_texto(D, fn_txt):
    """Protótipo de texto de cada Pokémon: média dos vetores das suas frases de treino."""
    todas, dono = frases_achatadas(D)
    return prototipos(fn_txt(todas), dono, D.C)


def sim_cos(A, B):
    """Similaridade de cosseno entre vetores já normalizados: (n, d) x (c, d) -> (n, c)."""
    return A.float() @ B.float().T


def sim_blip2(A, B):
    """BLIP-2: a imagem vira 32 vetores (um por query do Q-Former); a nota é a MAIOR similaridade das 32."""
    A, B = A.float(), B.float()
    if A.dim() == 3:                                   # imagens (n, 32, d) x textos (c, d)
        return torch.einsum('nqd,cd->ncq', A, B).amax(-1)
    return torch.einsum('nd,cqd->ncq', A, B).amax(-1)  # textos (n, d) x protótipos (c, 32, d)


def acuracia(S, y):
    """S: (N, C) notas; y: rótulos certos. Fração de vezes em que a maior nota é a do Pokémon certo."""
    return float((S.argmax(1).cpu().numpy() == np.asarray(y)).mean())


def metricas(S, y, familia):
    """Descrições -> Top-1, Top-5 e fração dos erros Top-1 que caem na mesma família evolutiva."""
    top5 = S.float().topk(5, dim=1).indices.cpu().numpy()
    y = np.asarray(y)
    acerto1 = top5[:, 0] == y
    erros = ~acerto1
    mesma = float((familia[top5[erros, 0]] == familia[y[erros]]).mean()) if erros.any() else float('nan')
    return {'top1': float(acerto1.mean()), 'top5': float((top5 == y[:, None]).any(1).mean()),
            'erros_mesma_familia': mesma}, top5


def avaliar_fold(D, nome, k, emb_img, fn_txt, tp, sim=sim_cos, salvar_em=None):
    """Mesmo protocolo para todos os modelos, no conjunto k.

    emb_img: vetores de TODAS as imagens (na ordem de D.df); fn_txt: lista de textos -> vetores;
    tp: protótipos de texto (usados na validação). Se salvar_em for uma pasta, guardamos as notas
    de cada descrição de teste (.npy), como o enunciado pede para os baselines.
    Devolve a linha de resultados e os protótipos de imagem.
    """
    df = D.df
    tr, va = df[df.fold != k], df[df.fold == k]
    protos = prototipos(emb_img[torch.as_tensor(tr.index.to_numpy())], tr.y.to_numpy(), D.C)
    val = sim(emb_img[torch.as_tensor(va.index.to_numpy())], tp)
    linha = {'modelo': nome, 'fold': k, 'val_img_texto': acuracia(val, va.y)}
    notas = {}
    if D.teste is not None:
        S = sim(fn_txt(list(D.teste.descricao_en)), protos)
        m, _ = metricas(S, D.teste.y, D.familia)
        linha.update(m)
        notas['teste'] = S
    S = sim(fn_txt(list(D.rapido.descricao_en)), protos)
    m, _ = metricas(S, D.rapido.y, D.familia)
    linha['rapido_top1'] = m['top1']
    notas['rapido'] = S
    if salvar_em is not None:
        salvar_em = Path(salvar_em)
        salvar_em.mkdir(parents=True, exist_ok=True)
        base = nome.lower().replace(' ', '_').replace('/', '').replace('(', '').replace(')', '')
        for parte, S in notas.items():
            np.save(salvar_em / f'{base}_fold{k}_notas_{parte}.npy', S.cpu().numpy().astype(np.float16))
    return linha, protos


def resumo(res):
    """Tabela com média ± desvio-padrão dos conjuntos, uma linha por modelo."""
    colunas = [('top1', 'Top-1'), ('top5', 'Top-5'), ('erros_mesma_familia', 'Erros na mesma família'),
               ('val_img_texto', 'Validação imagem→texto'), ('rapido_top1', 'Teste rápido Top-1')]
    linhas = []
    for modelo, g in res.groupby('modelo', sort=False):
        linha = {'modelo': modelo, 'conjuntos': len(g)}
        for c, nome in colunas:
            if c in g and g[c].notna().any():
                dp = g[c].std(ddof=1) if len(g) > 1 else 0.0
                linha[nome] = f'{g[c].mean():.3f} ± {dp:.3f}'
        linhas.append(linha)
    return pd.DataFrame(linhas).set_index('modelo')


# ---------------------------------------------------------------------------
# Visualização e registro dos testes da demo
# ---------------------------------------------------------------------------

def arte(D, nome):
    """Arte oficial do Pokémon (da tungdop2, salva na Parte 1; se faltar, baixa da PokéAPI)."""
    arq = D.dados / 'arte' / f"{D.meta[nome]['api']}.png"
    if arq.exists():
        return Image.open(arq).convert('RGB')
    return Image.open(requests.get(D.meta[nome]['arte'], stream=True, timeout=30).raw).convert('RGB')


def mostrar_palpites(D, descricao, scores, k=5, esperado=None):
    """Mostra os k palpites com a arte oficial e devolve [(nome, confiança), ...].

    scores: (C,) similaridades. A "confiança" é só o softmax das similaridades, para comparar
    os palpites entre si. Se `esperado` for dado, o palpite certo aparece em verde.
    """
    p = (100 * scores.float()).softmax(-1)
    top = p.topk(k)
    palpites = [(D.classes[int(i)], float(v)) for v, i in zip(top.values, top.indices)]
    fig, ax = plt.subplots(1, k, figsize=(2.9 * k, 3.9))
    for a, (nome, v) in zip(ax, palpites):
        a.imshow(arte(D, nome))
        a.set_title(f'{nome}\n{v:.0%}', fontsize=11, color='green' if nome == esperado else 'black')
        a.axis('off')
    titulo = f'"{descricao}"' + (f'   (esperado: {esperado})' if esperado else '')
    fig.suptitle(textwrap.fill(titulo, 100), fontsize=12, y=0.98)   # quebra descrições longas
    fig.tight_layout(rect=(0, 0, 1, 0.86))          # reserva o topo para a descrição: nada se sobrepõe
    plt.show()
    return palpites


def registrar_teste(D, descricao, palpites, esperado=None, modelo='', arquivo=None):
    """Guarda um teste da demo em dados/testes_registrados.csv (uma linha por teste, nunca apaga)."""
    arquivo = arquivo or (D.dados / 'testes_registrados.csv')
    nomes = [n for n, _ in palpites]
    linha = {'data_hora': datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'modelo': modelo,
             'descricao': descricao, 'esperado': esperado or '',
             'top1': nomes[0], 'confianca_top1': round(palpites[0][1], 3),
             'top5': ' | '.join(f'{n} ({v:.0%})' for n, v in palpites),
             'acertou_top1': (nomes[0] == esperado) if esperado else '',
             'acertou_top5': (esperado in nomes) if esperado else ''}
    if esperado and nomes[0] != esperado and esperado in D.meta and nomes[0] in D.meta:
        linha['erro_mesma_familia'] = D.meta[nomes[0]]['familia'] == D.meta[esperado]['familia']
    else:
        linha['erro_mesma_familia'] = ''
    pd.DataFrame([linha]).to_csv(arquivo, mode='a', header=not Path(arquivo).exists(), index=False)
    return linha


def grafico_resultados(todos):
    """Barras com média ± desvio-padrão de cada modelo (Top-1, Top-5 e validação)."""
    metr = [m for m in ['top1', 'top5', 'val_img_texto'] if m in todos and todos[m].notna().any()]
    nomes = {'top1': 'Top-1 (descrições de teste)', 'top5': 'Top-5 (descrições de teste)',
             'val_img_texto': 'Validação imagem→texto'}
    g = todos.groupby('modelo', sort=False)[metr]
    media, dp = g.mean(), g.std(ddof=1).fillna(0)
    fig, ax = plt.subplots(1, len(metr), figsize=(5.2 * len(metr), 0.55 * len(media) + 1.6), sharey=True)
    ax = np.atleast_1d(ax)
    for a, m in zip(ax, metr):
        a.barh(media.index, media[m], xerr=dp[m], color='tab:blue', alpha=0.8, capsize=3)
        a.set(title=nomes[m], xlim=(0, 1))
        a.grid(axis='x', alpha=0.3)
    ax[0].invert_yaxis()
    plt.tight_layout(); plt.show()


# nome usado nos arquivos de entrega (enunciado, seção 7): nome-sobrenome, dupla separada por _
NOME_ENTREGA = 'ana-tadim_nome-sobrenome'
