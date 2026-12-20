from JsonReaderWarGame import JsonReaderWarGame
import torch.nn as nn
from modelo_base import TablasEmbeddings
from modeloBatallas import BattleModeloBatalla
import torch

def loadData():
    jsonReader = JsonReaderWarGame()
    return jsonReader.load("data/R30_2026-12-18T21-49-26_30101.jsonl")
