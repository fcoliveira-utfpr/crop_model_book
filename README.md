# Análises e exemplos de modelos de culturas

Este repositório reúne materiais complementares ao livro **Modelagem de Culturas Agrícolas em Python**. A ideia é deixar as análises, os exemplos computacionais, os dados utilizados e as figuras em um lugar fácil de consultar, reproduzir e aproveitar em aula.

> Este repositório não contém o manuscrito completo do livro nem o pacote de software que acompanha sua implementação. Ele hospeda materiais de apoio: notebooks, dados e resultados gráficos.

## O que você encontra aqui

- `notebooks/`: notebooks organizados por capítulo (`cap01.ipynb`, `cap02.ipynb`, ...). Eles mostram aplicações, comparações e exemplos de modelos.
- `dados/raw/`: dados de entrada utilizados nas análises, agrupados por origem ou assunto (clima Xavier, IBGE, solos, economia e fenologia).
- `dados/processed/`: tabelas e resultados intermediários já preparados para algumas análises. Quando possível, prefira refazer esses resultados a partir dos dados de entrada.
- `figuras/`: figuras produzidas para ilustrar resultados e conceitos dos exemplos.

## Como começar

1. Abra um notebook em `notebooks/` no Jupyter ou no Google Colab.
2. Leia as primeiras células: elas indicam o tema, os dados e as bibliotecas utilizados.
3. Os arquivos de entrada estão em `dados/raw/`; resultados intermediários ficam em `dados/processed/`.
4. Salve novas figuras e tabelas em pastas próprias, sem substituir os dados de entrada.

Os notebooks foram preparados no contexto do livro e alguns utilizam funções do pacote `cropbook`, que não faz parte deste repositório. Assim, este projeto funciona como acervo de análises e exemplos de apoio, e não como uma distribuição independente de todo o ambiente necessário para executar cada capítulo. As dependências específicas de cada exemplo devem ser consultadas no próprio notebook.

## Dados e reprodutibilidade

Os dados foram copiados para que as análises tenham seus arquivos de entrada disponíveis junto aos notebooks, sem depender de caminhos locais da máquina do autor. Preserve os nomes e a organização dos arquivos ao atualizar os notebooks. Ao acrescentar uma nova fonte de dados, registre no notebook ou em um arquivo de documentação a origem, o período, as unidades e eventuais transformações aplicadas.

Os arquivos em `dados/processed/` são derivados e podem depender de versões específicas dos métodos ou bibliotecas. Consulte as células do notebook correspondente antes de reutilizá-los.

## Relação com o livro

O conteúdo aqui serve de apoio didático ao livro: permite inspecionar dados, acompanhar análises e explorar exemplos de modelos de culturas. Para o texto, os capítulos e o código completo que compõe o livro, consulte o repositório próprio do livro.
