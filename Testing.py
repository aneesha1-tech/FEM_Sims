import pickle
from FEM_Sims_electrodes import ElectrodeFEM
import matplotlib.pyplot as plt

with open("simulation_data_1.pkl", "rb") as file:
    all_data = pickle.load(file)

print(all_data)


fem = ElectrodeFEM(
        step_file= r"C:\Users\anees\Fall 2026 part time\FEM sims\Assembly\individual components\inside a cube\Made from scratch\three_electrodes.step",
        mesh_file=r"C:\Users\anees\myenv\FEM_sims-Body.msh"
    )
fem.PlotConvergence("simulation_data_1.pkl", [0, 0, 10])
fem.PlotTests("simulation_data_1.pkl")
