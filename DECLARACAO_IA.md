# Declaração de uso de inteligência artificial

> Modelo para o autor revisar e adaptar. As diretrizes do trabalho exigem que o papel da IA seja
> declarado; ajuste o texto ao que de fato aconteceu e confira o formato pedido pelo orientador.

**Ferramenta:** Claude (Anthropic), via Claude Code, em outubro de 2026.

**O que a IA produziu neste repositório:** a arquitetura do protótipo e o código dos módulos em
`endividamento/`, os testes em `tests/`, o benchmark em `benchmarks/`, o gerador de relatório, a
interface Streamlit (`app.py`) e este conjunto de documentos.

**O que foi decisão do autor** *(preencher)*: a pergunta de pesquisa, a formulação do ICSD, a
escolha de Trade-Off e Pecking Order, as hipóteses e a calibração dos parâmetros, a validação
com dados reais na etapa seguinte.

**Como o resultado foi verificado:** testes automáticos com referências independentes do solver
(fórmula fechada, busca em grade, folgas complementares, derivada numérica dos preços-sombra) e
benchmark contra uma heurística. Os testes verificam que o código implementa o modelo descrito;
**não** verificam que o modelo descreve a realidade — isso depende de dados reais.

**Limites conhecidos:** os parâmetros de `endividamento/config.py` são placeholders, não dados
empíricos; o backend Gurobi e o Streamlit real não foram executados no ambiente de
desenvolvimento (ver README).

Nome / data / assinatura: ______________________________
