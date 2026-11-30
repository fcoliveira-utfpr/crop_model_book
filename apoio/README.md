# Funções de apoio aos notebooks

Esta pasta contém apenas os módulos de modelo importados pelos notebooks deste repositório. O pacote completo do livro não é necessário para abrir os dados nem para executar os exemplos incluídos aqui.

Os módulos usam os dados locais por meio de `apoio.dados`: séries climáticas em `dados/raw/xavier/` e tabelas intermediárias em `dados/processed/`. Nenhum módulo desta pasta faz downloads de dados automaticamente.

Alguns exemplos também usam bibliotecas específicas, instaladas pelo bloco inicial do notebook quando necessário. O capítulo 14 lê simulações DSSAT já incluídas; o capítulo 15 tenta executar APSIM e recorre à tabela versionada se o executável não estiver disponível.
