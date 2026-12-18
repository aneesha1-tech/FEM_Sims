
# %% Imports

import gmsh
import numpy as np
import matplotlib.pyplot as plt
import math

from netgen.read_gmsh import ReadGmsh
import netgen.gui
from ngsolve import * #fix this later by importing only the necessary modules from ngsolve to avoid namespace pollution and improve code clarity

import pickle
import time


# %% Electrode FEM Class

class ElectrodeFEM:

    def __init__(self, step_file, mesh_file):

        # File paths
        self.step_file = step_file
        self.mesh_file = mesh_file
        
        ##Change these depending on the file, by looking at the surface tags in the gmsh GUI. The surface tags are the numbers that appear next to the surfaces in the 3D view. You can also use the inspect_surfaces() method to print out the surface tags and their bounding boxes.
        # Geometry
        self.cube = (3, 4)

        self.electrodes = [
            (3, 1),
            (3, 2),
            (3, 3)
        ]

        # Surface tags for top, middle and bottom electrodes
        self.top_surfaces = [1, 2, 3, 4]
        self.middle_surfaces = [5, 6, 7, 8]
        self.bottom_surfaces = [9, 10, 11, 12]
        # Surface tags for outer surfaces (for Dirichlet boundary conditions)
        self.outer_surfaces = [
            13, 14, 15, 16, 17, 18
        ]

        # NGSolve objects
        self.mesh = None
        self.gfu = None

        # Results
        self.energy = None
        self.capacitance = None

        # Boundary conditions
        self.bc_values = {
            "top_electrode": 0,
            "middle_electrode": 1,
            "bottom_electrode": 0
        }

        self.bc_boundaries = [
            "top_electrode",
            "middle_electrode",
            "bottom_electrode"
        ]

        # Gmsh state
        self.gmsh_initialized = False


    # -----------------------------------------------
    # Geometry
    # -----------------------------------------------

    def LoadGeometry(self): #this function helps to initialize, open the geometry in gmsh and synchronize it to make sure that all the entities are properly loaded and ready for further processing.

        gmsh.initialize()
        self.gmsh_initialized = True

        gmsh.open(self.step_file)

        gmsh.model.occ.synchronize()

        print("STEP geometry loaded.")


    def InspectSurfaces(self): #use this function to look at the surface tags and their bounding boxes. This is useful for identifying which surfaces correspond to which geometry entities (e.g., the electrodes and the outer boundaries).

        for dim, tag in gmsh.model.getEntities(2):

            bounds = gmsh.model.getBoundingBox(
                dim,
                tag
            )

            print(f"Surface {tag}: {bounds}")


    def InspectVolumes(self): #displays the limits of each volume tag in geometry. useful for double checking the bounding boxes of each volume and also can be used to make sure correct surfaces are selected

        for dim, tag in gmsh.model.getEntities(3):

            self.xmin, self.ymin, self.zmin, self.xmax, self.ymax, self.zmax = (
                gmsh.model.getBoundingBox(dim, tag)
            )

            print(f"\nVolume {tag}:")
            print(f"  X: {self.xmin:.3f} to {self.xmax:.3f}")
            print(f"  Y: {self.ymin:.3f} to {self.ymax:.3f}")
            print(f"  Z: {self.zmin:.3f} to {self.zmax:.3f}")


    def aa(self, volume_tag): #to visualize or debug a specfic volume. Useful when you need to figure out which volume tage corresponds to which entity/material
        #NOTE: You can view all the volumes by going to Tools -> Visibility and then selecting multiple geometry entities
        #NOTE: You can also label these volumes by going to Tools -> Options -> Geometry and then checking whichever  labels you want.
        volumes = gmsh.model.getEntities(3) 

        volume_tags = [
            tag for dim, tag in volumes
        ]

        if volume_tag not in volume_tags:

            print("Invalid volume tag.")
            print("Available tags:", volume_tags)

            return

        gmsh.model.setVisibility(
            gmsh.model.getEntities(),
            0,
            recursive=True
        )

        gmsh.model.setVisibility(
            [(3, volume_tag)],
            1,
            recursive=True
        )

        print(
            "Volume mass:",
            gmsh.model.occ.getMass(3, volume_tag)
        ) 

        print(
            "Bounding box:",
            gmsh.model.getBoundingBox(3, volume_tag)
        )

        gmsh.fltk.initialize()
        gmsh.fltk.run()


    def InspectBoundaries(self): #to display which volume is bounded by which srufaces. 
        #This is good for a sanity check to make sure that the surfaces you are assigning to the physical groups are actually bounding the volumes you expect them to.

        for dim, tag in gmsh.model.getEntities(3):

            boundary = gmsh.model.getBoundary(
                [(dim, tag)],
                combined=False,
                oriented=False
            )

            surface_tags = [
                surface[1]
                for surface in boundary
            ]

            print(
                f"Volume {tag}:",
                f"{len(boundary)} surfaces",
                surface_tags
            )


    # -----------------------------------------------
    # Geometry Processing
    # -----------------------------------------------

    def FragmentGeometry(self): #To split the overlapping geometries to avoid problems with meshing.
        #Useful for complex geometries where the surfaces of different volumes intersect. Fragmentation ensures that the mesh is generated correctly without overlapping elements.

        volumes = gmsh.model.getEntities(3)

        gmsh.model.occ.fragment(
            volumes,
            volumes
        )

        gmsh.model.occ.synchronize()

        print("Geometry fragmented.")

        # Surface and volume tags may have changed.
        self.InspectVolumes()
        self.InspectSurfaces()
        self.InspectBoundaries()


    def CreateVacuum(self): #Used to define the vacuum domain 

        vacuum, mapping = gmsh.model.occ.cut(
            [self.cube],
            self.electrodes,
            removeObject=True,
            removeTool=False
        )

        gmsh.model.occ.synchronize()

        self.vacuum_tags = [
            tag for dim, tag in vacuum
            if dim == 3
        ]

        self.electrode_tags = [
            tag for dim, tag in self.electrodes
            if dim == 3
        ]

        print("Vacuum volumes:", self.vacuum_tags)
        print("Electrode volumes:", self.electrode_tags)


    def AssignPhysicalGroups(self): #adds the physical groups to the geometry in gmsh.
        #Useful to add material properties like vacuum, electrodes. Also good for defining boundary conditions.

        gmsh.model.addPhysicalGroup(
            3,
            self.vacuum_tags,
            name="vacuum"
        )

        gmsh.model.addPhysicalGroup(
            3,
            self.electrode_tags,
            name="electrodes"
        )

        gmsh.model.addPhysicalGroup(
            2,
            self.top_surfaces,
            name="top_electrode"
        )

        gmsh.model.addPhysicalGroup(
            2,
            self.middle_surfaces,
            name="middle_electrode"
        )

        gmsh.model.addPhysicalGroup(
            2,
            self.bottom_surfaces,
            name="bottom_electrode"
        )

        gmsh.model.addPhysicalGroup(
            2,
            self.outer_surfaces,
            name="outer_boundary" #the outer box the geometry is embedded in for dirichlet conditions.
        )

        print("Physical groups assigned.")


    # -----------------------------------------------
    # Meshing
    # -----------------------------------------------

    def GenerateMesh(self, mesh_size): #generates the mesh with the desired mesh size, only the max mesh size can be adjusted for now.
        #mesh_size is in mm- as seen from FreeCAD
        gmsh.option.setNumber(
            "Mesh.MshFileVersion",
            2.2
        )
         # Set global mesh size
        gmsh.option.setNumber(
            "Mesh.CharacteristicLengthMax",
            mesh_size
        )
        gmsh.model.mesh.generate(3)

        gmsh.write(self.mesh_file)

        print("Mesh generated.")
        print("Mesh saved to:", self.mesh_file)
        self.mesh_size= mesh_size
        return self.mesh_size

    def CountElements(self):

        volume_entities = gmsh.model.getEntities(dim=3)
        total_elements =0
        for dim, tag in volume_entities:
            element_types, element_tags, _ = gmsh.model.mesh.getElements(dim,tag)
            for tags in element_tags:
        # Count total elements
                total_elements += len(tags)
        print(f"Total volume elements: {total_elements}")
        return total_elements

    def CloseGeometry(self): #to close the gmsh GUI and finalize the gmsh session. This is important to free up resources and avoid conflicts when loading the mesh into NGSolve.

        if self.gmsh_initialized:

            gmsh.finalize()

            self.gmsh_initialized = False

            print("Gmsh finalized.")


    # -----------------------------------------------
    # NGSolve
    # -----------------------------------------------

    def LoadMesh(self): #loads the mesh into NGSolve for finite element analysis. This is where the mesh generated in Gmsh is read and converted into a format that NGSolve can work with.
        ngmesh = ReadGmsh(self.mesh_file)
        self.mesh = Mesh(ngmesh)
        print("Mesh loaded into NGSolve.")
        print(
            "Boundaries:",
            self.mesh.GetBoundaries()
        )
        print(
            "Materials:",
            self.mesh.GetMaterials()
        )


    def SolvePotential(self): #solves the laplace equation to get the potential distribution in the geometry
        #This does not includes consideration of other materials than vacuum
        fes = H1( #Second order finite element space 
            self.mesh,
            order=2,
            dirichlet="|".join( #these are the dirichilet boundaries for solving the laplace
                self.bc_boundaries
            )
        )
        u, v = fes.TnT() #defining trial (u) and test functions (v) for the finite element space, constructs the weak form of laplace

        self.gfu = GridFunction(fes) #creating a grid function to hold the solution of the potential distribution at the finite element 

        boundary_values = self.mesh.BoundaryCF(# converts the boundary conditions into a coefficient function that can be used by NGSolve to use as Dirichilet boundary condition
            self.bc_values
        )

        self.gfu.Set( #Sets the potential values on the boundaries
            boundary_values,
            definedon=self.mesh.Boundaries(
                "|".join(self.bc_boundaries)
            )
        )

        # Laplace equation:
        # ∇²V = 0
        a = BilinearForm(fes) #makes the bilinear form for the weak form of the Laplace equation (sets up system of eqns)
        a += grad(u) * grad(v) * dx 
        a.Assemble() #Assembling the bilinear form into a matrix representation for solving the linear system.
        f = LinearForm(fes)
        f.Assemble()
        residual = f.vec - a.mat * self.gfu.vec
        self.gfu.vec.data += ( #solving the linear system of equations to get the potential distribution in the geometry (finds the inverse of the matrix and multiplies it by the residual to update the solution vector)
            a.mat.Inverse(fes.FreeDofs())
            * residual
        )
        return self.gfu
    
    def ElectricField(self):
        self.Electric_Field = -grad(self.gfu)
        return self.Electric_Field


    # -----------------------------------------------
    # Energy and Capacitance
    # -----------------------------------------------

    def CalculateEnergyAndCapacitance(self):

        E = grad(self.gfu)

        self.energy = Integrate(
            0.5 * E * E,
            self.mesh
        )


        self.capacitance = 2 * self.energy

        print("Stored energy:", self.energy)

        print("Capacitance:", self.capacitance)

        return self.energy, self.capacitance


    # -----------------------------------------------
    # Visualization
    # -----------------------------------------------

    def VisualizeSolution(self):
        Draw(self.gfu, self.mesh, "potential")
    

    
    def Array3D (self, nx=100, ny=100, nz=100, xmin = None, ymin= None, zmin= None, xmax= None, ymax= None, zmax=  None): #Samples the potential distribution from the FEM grid and creates a 3D array
        #sampling is a cube of nx*ny*nz points, the limits can be used to zoom into a specific part of the plot while keep same number of data points
        xmin = self.xmin if xmin is None else xmin #this will zoom into a specific part of the plot
        ymin = self.ymin if ymin is None else ymin
        zmin = self.zmin if zmin is None else zmin
        xmax = self.xmax if xmax is None else xmax
        ymax = self.ymax if ymax is None else ymax
        zmax = self.zmax if zmax is None else zmax
        
        #Creates evenly spaced points:
        x=np.linspace(xmin, xmax, nx) 
        y=np.linspace(ymin, ymax, ny)
        z=np.linspace(zmin, zmax, nz)
        V=np.full((nx, ny, nz), np.nan) #initialize the array to hold the potential values
        E=np.full((nx, ny, nz, 3), np.nan) #initialize the array to hold the electric field values
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    try:
                        V[i, j, k] = self.gfu(x[i], y[j], z[k])
                        point = self.mesh(x[i], y[j], z[k])
                        E[i, j, k][0] = self.Electric_Field[0](point)
                        E[i, j, k][1] = self.Electric_Field[1](point)
                        E[i, j, k][2] = self.Electric_Field[2](point)
                    except  Exception as e:
                        print(f"Error at ({i}, {j}, {k}): {e}")
                        raise
        self.x = x
        self.y = y
        self.z = z
        self.V = V
        self.E = E
        self.E_magnitude = np.sqrt(self.E[:,:,:,0]**2 + self.E[:,:,:,1]**2 + self.E[:,:,:,2]**2)
        #print(self.E_magnitude.shape)
        return 
        

        
    def PlotSlicePotential(self, axis, coordinate): #Plots a 2D slice of a potentil values for inputted axis and coordinate.
        if axis == 'x':
            index = np.argmin(np.abs(self.x - coordinate)) #subtracts the input coordinate from all the values in the self.x array, takes the absolute value of the differences, and then finds the index of the minimum difference. This index corresponds to the closest value in self.x to the specified coordinate.
            #the values in the self.x array are evenly spaced, so we can use np.argmin to find the index of the closest value to the specified coordinate
            slice_data = self.V[index, :, :] #This index is then used to extract the corresponding slice of the potential array self.V
            X, Y = np.meshgrid(self.y, self.z) #This will create a grid of  
            xlabel, ylabel = 'Y', 'Z'
        elif axis == 'y':
            index = np.argmin(np.abs(self.y - coordinate))
            slice_data = self.V[:, index, :]
            X, Y = np.meshgrid(self.x, self.z)
            xlabel, ylabel = 'X', 'Z'
        elif axis == 'z':
            index = np.argmin(np.abs(self.z - coordinate))
            slice_data = self.V[:, :, index]
            X, Y = np.meshgrid(self.x, self.y)
            xlabel, ylabel = 'X', 'Y'
        else:
            raise ValueError("Axis must be 'x', 'y', or 'z'")
        min_potential= np.min(slice_data)
        max_potential= np.max(slice_data)
        plt.figure(figsize=(8, 6))
        level = np.linspace(min_potential, max_potential, 30)
        plt.contourf(X, Y, slice_data.T, levels=level, cmap='viridis')
        plt.colorbar(label='Potential (V)')
        plt.xlabel(f'{xlabel} (mm)')
        plt.ylabel(f'{ylabel} (mm)')
        plt.title(f'Potential Slice at {axis}={coordinate}')
        plt.axis('equal')
        plt.tight_layout()
        plt.show()

    def PlotSliceElectricField(self, axis, coordinate,step=3): #Plots a 2D slice of Electric field for inputted axis and coordinate.
        #The density of the arrows can be changed by changing the step value when calling the function
        
        #slice the different components
        Ex = self.E[:, :, :, 0]
        Ey = self.E[:, :, :, 1]
        Ez = self.E[:, :, :, 2]
        
        #Different statements for different axis 
        if axis == 'z':
            index = np.argmin(np.abs(self.z - coordinate)) #find the index in the list
            slice_data = self.E_magnitude[:,:,index] #save the sliced data of E on that specific index
            X, Y = (self.x, self.y)
            xlabel, ylabel = 'X', 'Y'
            Ux=Ex[:,:,index] 
            Uy=Ey[:,:,index]

        elif axis == 'x':
            index = np.argmin(np.abs(self.x - coordinate))
            slice_data = self.E_magnitude[index,:,:]
            X, Y = (self.y, self.z)
            xlabel, ylabel = 'Y', 'Z'
            Ux=Ey[index,:,:]
            Uy=Ez[index,:,:]

        elif axis == 'y':
            index = np.argmin(np.abs(self.y - coordinate))
            slice_data = self.E_magnitude[:,index,:]
            X, Y = (self.x, self.z)
            xlabel, ylabel = 'X', 'Z'
            Ux=Ex[:,index,:]
            Uy=Ez[:,index,:]



        else:
            raise ValueError("Axis must be x, y, or z")
        
        threshold = 1e-6 #threshold to remove the arrows whose magnitude is close to 0
        Ux_norm=np.divide(Ux, slice_data,out=np.zeros_like(Ux), where=slice_data != 0)
        Uy_norm=np.divide(Uy, slice_data,out=np.zeros_like(Uy), where=slice_data != 0)
        mask = slice_data.T <= threshold #make a mask to remove the data whose E is 0
        Ux_plot = np.ma.array(Ux_norm.T, mask=mask) #new arrays with excluding the mask points
        Uy_plot = np.ma.array(Uy_norm.T, mask=mask)
        plt.figure(figsize=(8,6))
        plt.contourf(X, Y, slice_data.T, levels=30, cmap='inferno')
        plt.colorbar(label='Electric Field Magnitude (V/m)')
        plt.quiver(X[::step], Y[::step], Ux_plot[::step, ::step], Uy_plot[::step, ::step], color='white', edgecolor='black')
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.title(f'Electric Field Magnitude ({axis} = {coordinate})')
        plt.show()


    # -----------------------------------------------
    # Testing the simulation and storing the data
    # -----------------------------------------------
    def GenerateFilename(self, filename):

        base, extension = os.path.splitext(filename)

        counter = 1
        new_filename = filename

        while os.path.exists(new_filename):
            new_filename = f"{base} ({counter}){extension}"
            counter += 1

        return new_filename
    def StoreData(self, t, N, mesh_size, filename, volt_coordinates=None, delete_prev=0):
        
        if volt_coordinates is None:
            volt_coordinates = [
                [-7, 0, 14], #space b/w top and middle electrode (towards left)
                [-7, 0, 6], #space b/w bottom and middle electrode (towards left)
                [0, 0, 10], #space b/w hole of the middle electrode
                [-13, 0, 10], #left edge of middle electrode
                [-15, 0, 10] #left edge of middle electrode (2)
            ]

        #if we want to erase previous data
        if delete_prev & (os.path.exists(filename)): 
            with open(filename, "rb") as file:
                old_data = pickle.load(file)
            for file in old_data:
                detailed_filename = file.get("detailed_filename")
                if detailed_filename and os.path.exists(detailed_filename):
                    os.remove(detailed_filename)

            os.remove(filename)
            
            
               
        # Create dictionary for this simulation run
        plot_data= {"time":t, 
                    "Number of elements": N, 
                    "Max size of mesh elements": mesh_size, 
                    }

        # Store the potential at each coordinate
        voltage_point = {}
        for point in volt_coordinates:
            x, y, z = point

            # Find the closest sampled coordinates and find their index
            V_point = self.gfu(x, y, z)

            # Store coordinates and corresponding potential
            voltage_point[str(point)] = float(V_point)

        plot_data["voltages"] = voltage_point  
        

        #store all the voltages in the cube 
        all_voltages = {}
        for i in range(len(self.x)):
            for j in range(len(self.y)):
                for k in range(len(self.z)):
                    point = (self.x[i], self.y[j], self.z[k])
                    all_voltages[point] = self.V[i, j, k] 


        #loading previous simulation
        if delete_prev: #in case starting fresh
            all_plot_data = [] 
        else:
            try:
                with open(filename, "rb") as file:
                    all_plot_data=pickle.load(file)
            except FileNotFoundError:
                all_plot_data = []
        
        
        # Compare with the previous simulation
        if len(all_plot_data) > 0:
            previous_filename = all_plot_data[-1]["detailed_filename"]  # Get the filename of the previous simulation's detailed data
            with open(previous_filename, "rb") as file:
                previous_data = pickle.load(file)
            previous_voltages = previous_data["all_voltages"]  # Get the potential distribution from the previous simulation

            max_diff = max(
                    abs(all_voltages[key] - previous_voltages[key])
                    for key in all_voltages.keys()
                )

        else:
            max_diff = None
        plot_data["max_diff"] = max_diff #adds it to the dictionary for this simulation run
        
        detailed_volt_data = plot_data.copy() # add all the stuff in the plot_data dictionary to the detailed_volt_data dictionary
        detailed_volt_data["all_voltages"] = all_voltages #adds the entire potential distribution in the cube to the detailed_volt_data dictionary for later analysis if needed
        
        #save the solution of the potential distribution in a separate pickle file for detailed analysis in case needed later
        detailed_filename = f"detailed_mesh{mesh_size}.pkl"
        detailed_filename = self.GenerateFilename(detailed_filename)  # Generate a new filename if the file already exists
        with open(detailed_filename, "wb") as file:
            pickle.dump(detailed_volt_data, file)
            print(f"Detailed simulation data (solution to the potential distribution) saved to {detailed_filename}")
        plot_data["detailed_filename"] = detailed_filename  # Store the filename in the plot_data dictionary for reference

        #add the current simulation data with the previous simulations data and save it in a pickle file for later analysis
        all_plot_data.append(plot_data)
        with open(filename, "wb") as file:
            pickle.dump(all_plot_data, file)
            print(f"Simulation data saved to {filename}")
        return plot_data, detailed_filename  # Return both the plot data and the filename of the detailed data
        


    def PlotConvergence(self, filename, point):

        with open(filename, "rb") as file:
            all_data = pickle.load(file)

        point = str(point)

        mesh_sizes = []
        voltage_point = []
        max_diff = []

        for simulation in all_data:
            mesh_sizes.append(
                simulation["Max size of mesh elements"]
            )

            voltage_point.append(
                simulation["voltages"][point]
            )
            max_diff.append(
                simulation["max_diff"])

        deltaV_point=[]
        deltamn=[]
        for i in range(len(voltage_point)-1): #check this
            V= voltage_point[i]- voltage_point[i+1]
            deltaV_point.append(V)
            mn= str(mesh_sizes[i])+' '+str(mesh_sizes[i+1])
            deltamn.append(mn)



        plt.figure(1)
        plt.plot(mesh_sizes, voltage_point, marker='o')
        plt.xlabel("Maximum mesh element size (mm)")
        plt.ylabel("Potential (V)")
        plt.title(f"Mesh convergence at {point}")
        plt.gca().invert_xaxis()
        plt.grid()
        plt.show()
        
        plt.figure(2)
        plt.plot(deltamn, deltaV_point, marker='o')
        plt.xlabel("delta mn ")
        plt.ylabel("delta V (V)")
        plt.title(f"delta at {point}")
        plt.gca().invert_xaxis()
        plt.grid()
        plt.show()
    
        if len(max_diff) > 1:

            plt.figure(3)

            plt.plot(
                [f"{mesh_sizes[i-1]} to {mesh_sizes[i]}" for i in range(1, len(max_diff))],
                max_diff[1:],
                marker='o'
            )

            plt.xlabel("Mesh size (previous to current)")
            plt.ylabel("Max difference in potential (V)")
            plt.title("Maximum voltage difference between simulations")
            plt.grid()
            plt.show()

    def PlotTests(self, filename):
        with open(filename, "rb") as file:
             all_data = pickle.load(file)

        times= []
        mesh_sizes=[]
        total_vol_elements=[]

        for simulation in all_data:
            times.append(simulation["time"])
            mesh_sizes.append(simulation["Max size of mesh elements"])
            total_vol_elements.append(simulation["Number of elements"])
        
        plt.figure(1) #plot vol elements vs time taken for simulation
        plt.plot(total_vol_elements, times, marker='o')
        plt.xlabel("Number of Volume elements")
        plt.ylabel("Time (s)")
        plt.title(f"Volume element count vs Time taken for simulation")
        plt.grid()
        plt.show()

        plt.figure(2)
        plt.plot(mesh_sizes, times, marker='o')
        plt.xlabel("Maximum mesh element size (mm)")
        plt.ylabel("Time (s)")
        plt.title(f"Volume element count vs Time taken for simulation")
        plt.grid()
        plt.show()
        



    

# %% Main program

def main():

    fem = ElectrodeFEM(
        step_file= r"three_electrodes.step",
        mesh_file=r"C:\Users\anees\myenv\FEM_sims-Body.msh"
    )

    ## Geometry loading + inspection 
    fem.LoadGeometry()
    fem.InspectSurfaces()
    fem.InspectVolumes()

    ## Optional debugging/visualization
    #Check the NOTE under the display_volume function definition on how to use the GUI!
    #fem.DisplayVolume(2)
    #fem.InspectBoundaries()

    ##Geometry processing
    # Creating the vacuum domain (geometry processing)
    fem.CreateVacuum()
    #fem.FragmentGeometry()  # Uncomment if needed for complex geometries, it has InspectVolumes() and InspectSurfaces() calls inside to check the tags after fragmentation.

    ## Assigning physical groups
    #NOTE: Fragmentation can change the tags of surfaces and volumes, so inspect again after fragmentation to ensure that the correct tags are being used for physical group assignment.
    fem.AssignPhysicalGroups()

    ## Meshing
    mesh_size= fem.GenerateMesh(mesh_size=7)  # Adjust mesh size as needed, also store it to save later for testing
    #fem.DisplayVolume(4)  # Optional: Visualize the vacuum volume in Gmsh before closing
    fem.InspectVolumes()
    N= fem.CountElements()
    # Close Gmsh before loading the mesh into NGSolve.
    fem.CloseGeometry()

    # NGSolve
    fem.LoadMesh()

    start= time.time() #to test amount of time take by simulation
    fem.SolvePotential()
    stop = time.time ()
    t= stop-start

    fem.ElectricField()

    # Calculations
    #fem.CalculateEnergyAndCapacitance()

    # Visualization
    #fem.VisualizeSolution()

    #%%
    fem.Array3D(xmin = None, ymin= None, zmin= None, xmax= None, ymax= None, zmax=  None)  # Create a 3D array of potential values, the limits can be used to zoom into a specific part of the plot while keep same number of data points
    #fem.PlotSlicePotential(axis='y', coordinate=0)  # uses the Array3D to plot a slice at an axis and a specific slice coordinate.
    #fem.PlotSliceElectricField(axis='y', coordinate=0, step=2)


    sims_data= fem.StoreData(t, N,mesh_size, filename= "simulation_data_1.pkl", delete_prev=0) #use delete_prev=1 if you want to erase all previous data points
    #print(sims_data)
    #fem.PlotConvergence("simulation_data.pkl", [0, 0, 10])
    #fem.PlotZAxis()
    


# %% Run program

if __name__ == "__main__":

    main()

