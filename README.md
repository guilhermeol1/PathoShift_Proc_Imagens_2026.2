# PathoShift-CRC — Processamento robusto de imagens histopatológicas

Trabalho final de Processamento de Imagens (2026.2). Pipeline clássico (sem GPU) de
classificação de tiles H&E em 9 classes, comparando um **baseline** com uma
**proposta de pré-processamento** e avaliando a robustez a perturbações.

> Resultado experimental em dados públicos. **Não** é ferramenta de diagnóstico.

## Pergunta de investigação

A padronização de cor por imagem no espaço LAB, a filtragem de mediana e a
aumentação com perturbações sintéticas no treino tornam o classificador mais
robusto, medido pela queda de F1-macro da validação para o `robustness.csv`?

## Estrutura

```
pathoshift/            biblioteca
  data.py              manifestos e leitura dos TIFF
  perturb.py           perturbações (robustness.csv) e sorteio para aumentação
  preprocess.py        none | lab_norm | denoise | lab_norm+denoise
  features.py          76 descritores: HSV/LAB, LBP, GLCM, foco
  pipeline.py          conjuntos, extração paralela com cache, classificadores
scripts/
  compute_reference.py referência LAB (somente treino)
  eda.py               análise inicial dos dados
  run_experiments.py   ablação (2 classificadores x 4 pré-proc. x aumentação)
  predict.py           treino final + CSVs de predição (baseline / proposal)
  error_analysis.py    métricas, figuras e exemplos de erro
manifests/             manifestos oficiais (sem imagens)
results/               tabelas e JSONs gerados
figures/               figuras geradas
outputs/<config>/      predições e detalhes de cada configuração
evaluate_pathoshift_crc.mjs   avaliador oficial (Node >= 18)
```

## Ambiente

- Python 3.14 (testado em Windows 10), sem GPU
- Node.js >= 18 (apenas para o avaliador oficial)
- Hardware usado: AMD Ryzen 5 2500U (4 núcleos / 8 threads), 11 GiB RAM

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Dados

As imagens **não** fazem parte deste repositório. Aponte a variável
`PATHOSHIFT_DATA` para a raiz do pacote de imagens, que é a pasta que contém
`NCT-CRC-HE-100K-NONORM/`. O padrão é `./data`.

```powershell
$env:PATHOSHIFT_DATA = "C:\caminho\PathoShift-CRC-images"   # PowerShell
```
```bash
export PATHOSHIFT_DATA=/caminho/PathoShift-CRC-images       # bash
```

Usamos somente os 11.250 caminhos de `train.csv` e `validation.csv`.
O `robustness.csv` é gerado em tempo de execução a partir das imagens de validação.

## Reprodução (ordem dos comandos)

```bash
python scripts/compute_reference.py     # referência LAB (treino)      ~3 min
python scripts/eda.py                   # análise inicial               ~3 min
python scripts/run_experiments.py       # ablação + seleção             ~20 min (1ª vez)
python scripts/predict.py --config baseline
python scripts/predict.py --config proposal   # copia os CSVs de entrega para a raiz
python scripts/error_analysis.py        # figuras e results/summary.json

node evaluate_pathoshift_crc.mjs --manifest manifests/validation.csv --predictions predictions_validation.csv --output results/eval_validation.json
node evaluate_pathoshift_crc.mjs --manifest manifests/robustness.csv --predictions predictions_robustness.csv --output results/eval_robustness.json
```

As features ficam em cache em `cache/`. Apague essa pasta para recalcular do zero.

## Protocolo e seeds

| Item | Valor |
|---|---|
| Seed global (modelos) | `42` |
| Aumentação de treino | 1 cópia perturbada por imagem; seed por imagem `1_000_000 + i` |
| Validação perturbada interna (`valpert`) | seed por imagem `2_000_000 + i` |
| Perturbações oficiais | seed e parâmetros de cada linha do `robustness.csv` |
| Seleção do baseline | sem pré-proc./aum.; classificador com maior F1-macro na validação |
| Seleção da proposta | maior média de F1-macro em `val` e `valpert` |

O `robustness.csv` **não** é usado para treinar nem para escolher a configuração.
Ele é usado só na avaliação final. O `valpert` sorteia perturbações das mesmas
quatro famílias, com parâmetros em faixas fixadas a priori
(`pathoshift/perturb.py::random_perturbation`) e seeds disjuntas das oficiais.

### Interpretação das perturbações oficiais

O enunciado não fixa as fórmulas. Adotamos, com `x ∈ [0,1]`:

- `brightness_contrast`: `x' = clip((x − 0.5)·contrast + 0.5 + brightness)`
- `jpeg`: codificação/decodificação JPEG do OpenCV com `quality`
- `gaussian_blur`: `cv2.GaussianBlur` com σ = `sigma`
- `gaussian_noise`: `x + N(0, stddev)` na escala 0–255, `numpy.random.default_rng(seed)`

## Resultados (F1-macro, avaliador oficial)

| Configuração | Validação | Robustez | Queda |
|---|---|---|---|
| Baseline: HistGradientBoosting, sem pré-proc. | 0,967 | 0,708 | 0,259 |
| **Proposta: mediana 3×3 + aumentação** (entregue) | 0,965 | **0,923** | **0,042** |

A ablação completa está em `results/ablation.csv`. As métricas detalhadas estão em `results/summary.json`.
Treino do modelo final: 22 s. Inferência: ~66 s na validação e ~55 s na robustez (CPU, sem GPU).

## Fonte dos dados

Kather, J. N.; Halama, N.; Marx, A. (2018). *100,000 histological images of human
colorectal cancer and healthy tissue*. Zenodo. https://doi.org/10.5281/zenodo.1214456
(subconjunto PathoShift-CRC do `NCT-CRC-HE-100K-NONORM`). Ver `CITATION.md`.
