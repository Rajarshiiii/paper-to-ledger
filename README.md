# Paper to Ledger: Invoice & Receipt Understanding at Scale
AAIML Term Project, Group 6, IIM Visakhapatnam.

Selective automation for accounts payable: extract vendor, date, tax, total and line items
from scanned invoices/receipts with CNN + RNN + DNN models, estimate confidence, and auto-post
only invoices that clear an agreed error ceiling. GenAI is used only as an independent validator.

## Layout
- `src/p2l/`: reusable code
- `notebooks/`: numbered notebooks, run in order
- `app/`: Streamlit presentation dashboard + live phone demo
- `configs/`, `results/`, `reports/`
