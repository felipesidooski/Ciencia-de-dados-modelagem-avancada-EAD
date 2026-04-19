# Projeto de AED para Telecom Churn - FELIPE SIDOOSKI

Este projeto organiza uma Analise Exploratoria de Dados (AED) em modulos Python separados, com foco em uso didatico no Google Colab. A estrutura foi pensada para deixar o notebook mais claro, reaproveitavel e facil de justificar na entrega academica.

O dataset alvo e o conjunto `mnassrib/telecom-churn-datasets`, especialmente o arquivo `churn-bigml-80.csv`, que costuma ser a base principal para exploracao inicial por conter a maior parte dos registros.

## Objetivos da implementacao

As classes foram separadas para refletir as etapas naturais de uma AED:

1. carregar e apresentar os dados;
2. tratar problemas de padronizacao e qualidade;
3. estudar o comportamento individual de cada variavel;
4. estudar relacoes entre varias variaveis, com foco especial na variavel alvo `Churn`.

Essa divisao ajuda em quatro pontos importantes:

- deixa o notebook mais legivel;
- evita repeticao de codigo;
- permite reaproveitar os mesmos metodos em outras bases;
- facilita explicar a arquitetura e as decisoes da equipe no relatorio.

## Estrutura dos arquivos

- [data_loader.py](./data_loader.py): classe de carregamento e apresentacao inicial.
- [data_cleaner.py](./data_cleaner.py): classe de tratamento e padronizacao.
- [univariate_analyzer.py](./univariate_analyzer.py): classe de analise univariada.
- [multivariate_analyzer.py](./multivariate_analyzer.py): classe de analise multivariada.
- [main.py](./main.py): interface de linha de comando para acionar os processamentos.
- [requirements.txt](./requirements.txt): dependencias necessarias para o projeto.

### `DataLoader`

Responsabilidade:

- ler o arquivo;
- validar se ele existe;
- guardar o `DataFrame` carregado;
- gerar tabelas de apresentacao da base.

### `DataCleaner`

Responsabilidade:

- padronizar nomes e valores;
- converter tipos;
- tratar ausentes;
- remover duplicatas;
- manter um log das acoes executadas.

### `UnivariateAnalyzer`

Responsabilidade:

- detectar automaticamente o tipo da coluna;
- resumir estatisticas e frequencias;
- gerar visualizacoes coerentes com o tipo da variavel.

### `MultivariateAnalyzer`

Responsabilidade:

- estudar correlacoes;
- comparar varias colunas com uma variavel alvo;
- analisar a relacao entre duas variaveis quaisquer;
- gerar tabelas e graficos para comparacoes numericas e categoricas.

## Dependencias

O projeto usa bibliotecas comuns em ciencia de dados e compativeis com Google Colab:

- `pandas`
- `matplotlib`
- `seaborn`
- `kagglehub`

No Colab, normalmente elas ja estao disponiveis. Se necessario:

```python
!pip install pandas matplotlib seaborn kagglehub
```

Ou, em ambiente local:

```bash
pip install -r requirements.txt
```

## Execucao pela `main.py`

Foi adicionada uma interface de linha de comando para facilitar testes locais e
execucoes rapidas fora do notebook.

O comportamento atual da `main.py` e:

- baixar o dataset diretamente do Kaggle usando `kagglehub.dataset_download`;
- extrair os arquivos em uma pasta temporaria;
- processar o CSV solicitado;
- apagar automaticamente a copia temporaria usada no processamento ao final.

Ou seja, o projeto nao depende mais de manter o CSV salvo localmente de forma
permanente.

### Download com `kagglehub`

O download segue o formato recomendado pelo Kaggle:

```python
import kagglehub
path = kagglehub.dataset_download("mnassrib/telecom-churn-datasets")
print("Path to dataset files:", path)
```

Observacao:

- o `kagglehub` pode manter um cache interno do dataset;
- a `main.py` copia os arquivos para uma pasta temporaria propria;
- essa copia temporaria e apagada automaticamente ao fim da execucao.

### Argumentos suportados

- `--file`: nome do arquivo CSV dentro do dataset do Kaggle. Obrigatorio.
- `--dataset`: identificador do dataset no Kaggle. O padrao e `mnassrib/telecom-churn-datasets`.
- `--presentatio`: apresenta os dados carregados.
- `--presentation`: alias de `--presentatio`.
- `--clean`: executa o pipeline basico de limpeza e mostra o resultado.
- `--uni-<nome_da_coluna>`: executa analise univariada da coluna informada.
- `--target`: define a variavel alvo das analises multivariadas. O padrao e `churn`.
- `--multi-corr`: executa matriz de correlacao. Pode receber `auto` ou colunas separadas por virgula.
- `--multi-target`: compara varias colunas com a variavel alvo. Pode receber `auto` ou colunas separadas por virgula.
- `--multi-rel X Y`: analisa a relacao entre duas variaveis. Pode ser repetido.
- `--hue`: coluna opcional para colorir graficos de relacao.

### Exemplos de uso

Apresentar o dataset:

```bash
python main.py --file churn-bigml-80.csv --presentatio
```

Apresentar o dataset com alias:

```bash
python main.py --file churn-bigml-80.csv --presentation
```

Executar limpeza:

```bash
python main.py --file churn-bigml-80.csv --clean
```

Executar analise univariada de uma coluna:

```bash
python main.py --file churn-bigml-80.csv --uni-churn
```

Executar analise univariada de varias colunas:

```bash
python main.py --file churn-bigml-80.csv --uni-churn --uni-total_day_minutes
```

Combinar apresentacao, limpeza e analise:

```bash
python main.py --file churn-bigml-80.csv --presentatio --clean --uni-customer_service_calls
```

Executar matriz de correlacao com selecao automatica das colunas numericas:

```bash
python main.py --file churn-bigml-80.csv --multi-corr
```

Executar matriz de correlacao com colunas especificas:

```bash
python main.py --file churn-bigml-80.csv --multi-corr total_day_minutes,total_day_charge,total_eve_minutes,total_eve_charge
```

Comparar varias colunas com a variavel alvo `churn`:

```bash
python main.py --file churn-bigml-80.csv --multi-target international_plan,voice_mail_plan,customer_service_calls,total_day_minutes
```

Comparar todas as colunas com a variavel alvo `churn`:

```bash
python main.py --file churn-bigml-80.csv --multi-target
```

Analisar relacao entre duas variaveis:

```bash
python main.py --file churn-bigml-80.csv --multi-rel total_day_minutes total_day_charge
```

Analisar relacao entre duas variaveis com separacao por `churn`:

```bash
python main.py --file churn-bigml-80.csv --multi-rel total_day_minutes total_day_charge --hue churn
```

Combinar analises multivariadas:

```bash
python main.py --file churn-bigml-80.csv --multi-corr --multi-target international_plan,customer_service_calls --multi-rel international_plan churn
```

### 1. Carregamento e apresentacao dos dados

Use a classe `DataLoader` para:

- carregar o CSV;
- exibir dimensoes da base;
- mostrar amostra de linhas;
- gerar resumo global;
- gerar volumetria por coluna.

Exemplo:

```python
from data_loader import DataLoader

loader = DataLoader("/content/churn-bigml-80.csv")
df = loader.load()

display(loader.overall_summary())
display(loader.column_summary())
display(loader.preview())
display(loader.describe_data())
```

### 2. Tratamento dos dados

Use a classe `DataCleaner` para:

- padronizar nomes de colunas;
- remover espacos em texto;
- normalizar colunas binarias;
- converter tipos;
- tratar ausentes;
- remover duplicatas.

Exemplo:

```python
from data_cleaner import DataCleaner

cleaner = DataCleaner(df)
cleaner.standardize_column_names()
cleaner.strip_string_values()
cleaner.normalize_binary_columns(
    columns=["international_plan", "voice_mail_plan", "churn"],
    output="category",
)
cleaner.convert_types({"area_code": "category"})
cleaner.handle_missing(strategy="auto")
cleaner.remove_duplicates()

df_clean = cleaner.get_dataframe()
display(cleaner.get_treatment_log())
```

### 3. Analise univariada

Use a classe `UnivariateAnalyzer` para investigar uma coluna por vez.

Exemplo:

```python
from univariate_analyzer import UnivariateAnalyzer

uni = UnivariateAnalyzer(df_clean)

display(uni.analyze("customer_service_calls")["summary_table"])
display(uni.analyze("international_plan")["summary_table"])
```

### 4. Analise multivariada

Use a classe `MultivariateAnalyzer` para estudar relacoes entre varias colunas.

Exemplo:

```python
from multivariate_analyzer import MultivariateAnalyzer

multi = MultivariateAnalyzer(df_clean, target="churn")

display(multi.correlation_analysis())

results = multi.target_analysis(
    ["international_plan", "voice_mail_plan", "customer_service_calls", "total_day_minutes"]
)

for column_name, table in results.items():
    print(column_name)
    display(table)
```

## Dados mais importantes no dataset de churn

Na base `telecom churn`, algumas colunas merecem atencao especial por seu papel analitico:

- `churn`: variavel alvo. Quase toda analise multivariada deve considera-la.
- `international_plan`: costuma ter relacao relevante com cancelamento.
- `voice_mail_plan`: util para comparar perfis de clientes.
- `customer_service_calls`: frequentemente indica insatisfacao ou atrito com o servico.
- `account_length`: pode indicar permanencia e estabilidade do cliente.
- `total_day_minutes`, `total_eve_minutes`, `total_night_minutes`, `total_intl_minutes`: medem uso do servico.
- `total_day_charge`, `total_eve_charge`, `total_night_charge`, `total_intl_charge`: sao metricas derivadas do consumo e tendem a ter correlacao forte com os minutos correspondentes.
- `area_code`: embora pareca numerica, muitas vezes faz mais sentido trata-la como categorica.
- `state`: pode enriquecer a exploracao, mas precisa de cuidado por ter muitas categorias.
