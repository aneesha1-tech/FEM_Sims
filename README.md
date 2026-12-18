# Potential Distribution simulations
This program simulates a 3D model's potential distribution and electric fields  in a defined area. It's useful for microscope lenses. This program simulates the Einzel lens (three cylinders as electrodes with holes at the center) and it might require some changes if a different geometry is used.

## Setting up Environment
1. Install the Visual C++ Redistributable from [here](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)
2. Install plain 3.12 version of Python (not Anaconda's Python)
During installation:
    - Check "Add python.exe to PATH"
    - Use "Windows installer (64-bit)" — the amd64 build
3. Verify afterward in a fresh terminal:
    ```powershell
    python --version
    where.exe python
    ``` 
    -  The first path returned by where.exe python should point to your Python install (e.g. ...\Programs\Python\Python312\python.exe), not an Anaconda path.
4.  Create an isolated virtual environment in terminal using:
    ```powershell
    cd C:\path\to\your\project
    python -m venv ngsolve_env
    ngsolve_env\Scripts\activate
    python -m pip install --upgrade pip
    ```
5. After cloning this repository use the requirements.txt to download all the pre-requirements for this code
6. The script is in FEM_sims_electrodes.py and the Testing.py is the program for testing the code. Please go over the geometry and Meshing before running the Testing.py otherwise it will show errors.
7. Read the comments in the program if there are any issues.

## Geometry and Meshing 
Recommended geometry pipeline: \
CAD tool (e.g. FreeCAD) → export STEP file → import into Gmsh via Python → tag physical groups → generate mesh → export MSH2 for NGSolve. Avoid hand-editing .geo files in a text editor after Gmsh has touched them — Gmsh can silently overwrite them with internal option dumps instead of your geometry. Do all geometry/meshing scripting through the gmsh Python API, not the GUI or manual file edits.
1. Import the STEP file and inspect entities and surfaces/volumes by geometry. Use bounding boxes to figure out which numbered surfaces correspond to which physical part by using the functions: InspectSurfaces( ), InspectVolumes( ), DisplayVolume( ), etc.
2. You can use DisplayVolume ( ) to check the surfaces too by enabling them (as mentioned in the function's notes)




