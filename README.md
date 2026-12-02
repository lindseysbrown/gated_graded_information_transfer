**gated_graded_information_transfer**

This repository contains models and analysis code for Brown*, So* et al. 2025, *bioRxiv*.

Each folder contains the code to produce each panel of the figure. To produce the PSTH plots (Fig3C, Fig3E, Fig4C, and Fig4E), the simulation parameter at the start of the file should be set to 'PSTH'. To produce the heatmap plots, the files (Fig3C.py, Fig3E.py, Fig4C.py, and Fig4E.py) should be reran with the simulation parameter set to 'HeatmapData' to save the data in the pickle files needed to run Fig3D.py, Fig3F.py, Fig4D.py, and Fig4F.py.

The analysis in Fig. 5 is based on the dataset from So & Shadlen (2022), *Neuron*. This dataset is available at: It is available at: https://data.mendeley.com/datasets/ptcvtxg55j/1.

Fig. S1B is generated using the anterior cingulate cortex (ACC) and retrosplenial (RSC)  data presented in Brown et al. (2026), *Nature Communications*. Code to produce these panels with information on how to access the data is available at: https://github.com/lindseysbrown/evidence_accumulation_through_sequences.    