"""Start the interface: py -m streamlit run Milestone3/chatbot/app.py"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Milestone3.chatbot.ui.streamlit_app import main  # noqa: E402

main()
