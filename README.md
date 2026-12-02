<div align="center">

# OPTIMIZATION 2026

**Material da disciplina de Otimização 2026/1 do Programa de Pós-Graduação em Engenharia Elétrica da UFAM e atividades entregues.**

</div>

<div align="justify">

## 1 O QUE É

Este repositório é uma cópia (*fork*) do repositório oficial da disciplina Otimização 2026, do Programa de Pós-Graduação em Engenharia Elétrica (PPGEE) da Universidade Federal do Amazonas (UFAM). Não se trata de programa: o repositório reúne os materiais das aulas, os enunciados das atividades e a pasta de submissão dos trabalhos do aluno.

O repositório original é utilizado pelo docente para disponibilizar o conteúdo e receber as submissões; esta cópia serve para acompanhar o material e preparar as entregas antes de enviá-las ao repositório da disciplina.

## 2 O QUE FAZ

- **Materiais das aulas** (`materiais/AULAXX/`): slides, notas de aula, códigos em Julia e Python e referências, incluindo introdução à otimização, conjuntos e funções convexas, revisão de álgebra linear e cálculo, condições de otimalidade (sem restrições, com restrições de igualdade e de desigualdade), algoritmos de solução e métodos quase-Newton.
- **Problemas de escalonamento**: *notebooks* em Julia sobre escalonamento de máquina, *job shop* (subconjunto da JSPLIB) e *flow shop*, com análise de complexidade, decomposições e as instâncias de dados correspondentes.
- **Atividades** (`atividades/AULAXX/` e `atividades/TRABALHOXX/`): enunciados em PDF, *notebooks* base e instruções dos trabalhos.
- **Submissões do aluno** (`alunos/<usuário do GitHub>/AULAXX/`): *notebooks*, scripts em Julia, resultados e gráficos das atividades resolvidas.

## 3 TELAS

Este repositório reúne documentos e não possui telas de programa.

## 4 COMO INSTALAR

Não há instalação. O material é acessado diretamente no GitHub, em <https://github.com/regivaldsud/optimization2026>, ou clonado com:

```bash
git clone https://github.com/regivaldsud/optimization2026.git
```

Para executar os *notebooks*, é necessário ter o Jupyter com o *kernel* de Julia (pacotes JuMP e HiGHS) e, quando aplicável, Python.

## 5 COMO USAR

1. Consulte em `materiais/AULAXX/` o conteúdo da aula correspondente.
2. Leia o enunciado da atividade em `atividades/AULAXX/` ou `atividades/TRABALHOXX/`.
3. Resolva a atividade na pasta `alunos/<usuário do GitHub>/AULAXX/`, mantendo a numeração das aulas no padrão `AULA01`, `AULA02`, …, `AULA10`.
4. Envie a submissão ao repositório da disciplina, conforme as regras abaixo.

Regras da disciplina: o nome da pasta do aluno deve ser exatamente o usuário do GitHub; cada atividade é submetida dentro da pasta da aula correspondente; o `README.md` da pasta do aluno deve conter o nome completo e, para alunos regulares, o número de matrícula. Não é permitido alterar arquivos de outros alunos nem a estrutura do repositório; devem ser submetidos apenas os arquivos necessários.

## 6 DADOS E SEGURANÇA

O repositório é público e contém apenas material didático e atividades acadêmicas. Dados pessoais exigidos pela disciplina (nome completo e matrícula) devem ser informados somente no `README.md` da pasta do aluno, conforme a regra da disciplina; nenhuma senha, token ou outro dado sensível deve ser incluído nos arquivos.

## 7 DESENVOLVIMENTO

Tecnologias utilizadas: Julia (JuMP e HiGHS), Python (quando aplicável) e Jupyter Notebooks.

Estrutura do repositório:

```
optimization2026/
├── materiais/     materiais de cada aula (AULAXX/)
├── atividades/    enunciados e arquivos base (AULAXX/, TRABALHOXX/)
└── alunos/        submissões, uma pasta por usuário do GitHub (alunos/<usuário>/AULAXX/)
```

Para atualizar esta cópia com o repositório original da disciplina, use a opção *Sync fork* do GitHub ou `gh repo sync regivaldsud/optimization2026`. As instâncias de dados de *flow shop* acompanham sua própria licença em `materiais/AULA06/fssp_problems/LICENSE_dataset.txt`.

</div>

---

<div align="center"><sub>Família SIGER — abre e atualiza pelo SIGERALL.</sub></div>
