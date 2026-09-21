#!/bin/bash

# Lancer la première app en background
poetry run streamlit run /home/toto/Documents/A2RL_Stage/src/tools/app_streamlit/app_annotation.py --server.port 8501 --server.address 127.0.0.1 &

# Lancer la deuxième app en background
poetry run streamlit run /home/toto/Documents/A2RL_Stage/src/tools/app_streamlit/app_predict.py --server.port 8502 --server.address 127.0.0.1 &

# Attendre que tous les processus enfant restent actifs
wait

