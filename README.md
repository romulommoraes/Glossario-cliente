# 📊 Glossário de Dados Automatizado (CSV → Semântica → CSV/JSON)

Este projeto gera automaticamente um **glossário de dados estruturado** a partir de arquivos CSV, enriquecendo os campos com:

- Nome amigável (em português, com acentos)
- Tipo inferido
- Sinonímias (via IA leve + WordNet)
- Relações semânticas (campos relacionados e redundância potencial)
- Descrição opcional (via LLM local ou heurística)

O resultado final é exportado em:

- CSV (para BI / QuickSight / Excel)
- JSON (para integração com sistemas)

---

# 🧠 Visão Geral da Arquitetura

Pipeline principal:

```text
CSV → Inferência → Normalização → Semântica → Classificação → Exportação