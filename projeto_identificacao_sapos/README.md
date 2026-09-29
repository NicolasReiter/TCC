# Identificação de indivíduos de sapos

Projeto Python para organizar um pipeline de visão computacional capaz de identificar **indivíduos** de uma espécie de sapo a partir de imagens. A identificação individual é um problema de classificação supervisionada: cada indivíduo deve ter um identificador consistente, como `sapo_001`, e não apenas o nome da espécie.

## Estrutura

```text
.
├── configs/                 # Configurações versionadas de treino e inferência
├── data/
│   ├── raw/                 # Imagens originais; não editar
│   ├── interim/             # Resultados intermediários
│   ├── processed/           # Dataset pronto para treinamento
│   └── metadata/            # CSV/JSON com rótulos, locais e datas
├── models/                 # Pesos e checkpoints (não versionar arquivos grandes)
├── notebooks/               # Explorações e análises
├── reports/                # Métricas, gráficos e previsões
├── src/sapo_identification/ # Código da aplicação
└── tests/                  # Testes automatizados
```

## Preparação do ambiente

```bash
python -m venv .venv
source .venv/bin/activate       # Linux/macOS
python -m pip install -e '.[ml,dev]'
```

## Organização das imagens

Para começar, organize os arquivos por indivíduo:

```text
data/raw/
├── sapo_001/
│   ├── imagem_001.jpg
│   └── imagem_002.jpg
└── sapo_002/
    └── imagem_001.jpg
```

Use imagens de qualidade e diversidade suficientes (ângulos, iluminação, distância e ambiente). Registre metadados em `data/metadata/metadata.csv`, evitando vazamento entre treino e validação: imagens quase idênticas da mesma sessão devem permanecer no mesmo particionamento.

> **Importante:** se o objetivo for reconhecer sapos nunca vistos durante o treinamento, o problema não é classificação tradicional por indivíduo. Nesse caso, considere aprendizado métrico (embeddings, Siamese/Triplet) e avaliação por indivíduo não observado.

## Treinamento

Edite `configs/default.yaml` e execute:

```bash
sapo-train --config configs/default.yaml
```

O pipeline usa `ImageFolder` e um modelo ResNet pré-treinado quando PyTorch/Torchvision estão instalados. O checkpoint, o mapeamento de classes e as métricas são salvos em `models/` e `reports/`.

## Inferência

```bash
sapo-predict --model models/best.pt --image data/raw/sapo_001/imagem_001.jpg
```

## Qualidade e ética dos dados

- Separe treino, validação e teste por sessão de captura, quando possível.
- Documente espécie, local, data, fotógrafo, dispositivo e condições de captura.
- Não use o modelo para afirmar identidade com baixa confiança; registre a probabilidade e permita a classe `desconhecido`.
- Verifique permissões de uso das imagens e evite dados de localização sensíveis de espécies ameaçadas.
- Acompanhe precisão, recall, matriz de confusão e desempenho por condição de iluminação/local.

## Testes e lint

```bash
pytest
ruff check .
```

## Próximos passos recomendados

1. Criar um manifesto de metadados e validar duplicatas.
2. Implementar divisão por sessão de captura.
3. Adicionar aumento de dados e early stopping.
4. Comparar classificação por indivíduo com embeddings e busca por similaridade.
5. Definir um limiar de rejeição para imagens que não pertencem a indivíduos conhecidos.
