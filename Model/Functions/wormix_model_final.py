#Import libraties
import numpy as np
#import Functions.interaction_functions_vectorized as intfunc_vec

########################################################################################################################################
#### Distance functions
########################################################################################################################################

def correctdiff_vectorized(diffs, xsize, ysize): #JACOB FUNCTION
    # Vectorized correction for periodic boundaries
    diffs[:, 0] = np.where(diffs[:, 0] < -xsize / 2, diffs[:, 0] + xsize, diffs[:, 0])
    diffs[:, 0] = np.where(diffs[:, 0] > xsize / 2, diffs[:, 0] - xsize, diffs[:, 0])
    diffs[:, 1] = np.where(diffs[:, 1] < -ysize / 2, diffs[:, 1] + ysize, diffs[:, 1])
    diffs[:, 1] = np.where(diffs[:, 1] > ysize / 2, diffs[:, 1] - ysize, diffs[:, 1])
    return diffs

def diffs_periodic_vectorized(ptcls, xsize, ysize): #JACOB FUNCTION
    numparticles = len(ptcls)
    pos = ptcls[:, 0:2]
    vel = ptcls[:, 2:4]

    # Initialize the result array
    result = np.empty((numparticles, numparticles, 5))

    # Calculate position differences and apply periodic boundary conditions
    diffs = pos - pos[:, np.newaxis]
    diffs = correctdiff_vectorized(diffs.reshape(-1, 2), xsize, ysize).reshape(numparticles, numparticles, 2)

    # Calculate distances
    dists = np.sqrt(np.sum(diffs**2, axis=2))

    # Calculate velocity differences
    vdiffs = vel - vel[:, np.newaxis]

    # Combine the results
    result = np.concatenate((diffs, dists[:, :, np.newaxis], vdiffs), axis=2)

    return result


##################################
#misc functions, used to help with calculations
def Vlen_array(vecarray):
    return np.sqrt(vecarray[:,0]**2+vecarray[:,1]**2)

def Vlen(vec):  # vector length
    return np.sqrt(vec[0]*vec[0]+vec[1]*vec[1]) 

def normAngle(angles):
        return np.arctan2(np.sin(angles),np.cos(angles))

##################################
#MODIFIED MIX INTERACTION FUNCTION (VECTORIZED)
# Model function, to get zonal desired direction

def getModelDirections_vectorized(social_matrix,numworms,diff,r_repulsion,r_attract):
    
    #Socialmult is the beta parameter interaction matrix
    #socialmult = np.ones((numworms,numworms)) 
    socialmult = social_matrix

    # keep these as single numbers, or add a dimension if they are a single array. (make for proper element-wise comparison)
    float_or_int = lambda x:  (type(x)==float)|(type(x)==int)
    r_r = r_repulsion if float_or_int(r_repulsion) else np.array(r_repulsion)[:,np.newaxis]
    r_a = r_attract if float_or_int(r_attract) else np.array(r_attract)[:,np.newaxis]

    # Initialize arrays
    repdir = np.zeros((numworms, 2))
    attractdir = np.zeros((numworms, 2))
    numrep = np.zeros(numworms, dtype=int)

    # Calculate distances
    distances = diff[:, :, 2]
    np.fill_diagonal(distances, np.inf)

    # Zones
    in_repulsion_zone = (distances <= r_r)
    in_attraction_zone = (distances <= r_a) 


    # Repulsion
    repulsion_contrib = -diff[:, :, 0:2] / distances[:, :, np.newaxis]
    repdir = np.sum(repulsion_contrib * in_repulsion_zone[:, :, np.newaxis], axis=1)
    numrep = np.sum(in_repulsion_zone, axis=1)
    
    # Attraction
    attraction_contrib = socialmult[:, :, np.newaxis] * diff[:, :, 0:2] / distances[:, :, np.newaxis] 
    #attraction_contrib =  diff[:, :, 0:2] / distances[:, :, np.newaxis]

    attractdir = np.sum(attraction_contrib * in_attraction_zone[:, :, np.newaxis], axis=1)

    # Determine new direction for each particle
    newdir = np.zeros((numworms, 2))

    for i in range(numworms):
        if numrep[i] > 0:
            newdir[i] = repdir[i]
            
        else:
            newdir[i] =  attractdir[i]
            
        vlennewdir = np.linalg.norm(newdir[i])
        if vlennewdir > 0:
            newdir[i] /= vlennewdir

    return newdir





########################################################################################################################################
#### INITIALIZE MODEL PARAMETERS
########################################################################################################################################


class model_parameters:
    def __init__(self,numparticles,numparticles1,numparticles2,numsteps):
             
            #---------------------------
            # Input parameters 
            #---------------------------
            self.num_worms = numparticles #Number of particles 
            self.num_steps = numsteps #Total number of steps
            self.dt = 0.1 #integration time step

            self.num_worms_1 = numparticles1
            self.num_worms_2 = numparticles2

            #Arena size
            self.Lx = 10000 #10000  #Arena size (micrometers)
            self.Ly = 10000 #10000  #Arena size (micrometers)

            #Speed dynamics
            self.mu_s = 200 #( mu_m / s)
            self.tau_s = 1.5 #(s)
            self.D_s =  200 #(( mu_m s)^2 / s )


            self.mu_0 = 200 #Density dependent velocity
            self.mu_d = 1.0 #Density dependent velocity
            self.mu_c = 1.0 #Density dependent velocity

            #Diffusive turning with drift
            self.tau_psi = 0.1 #(s)
            self.D_psi = 0.05 #(rad^2 /s)

            #Forward and reverse turns
            self.tau_fwd = 50 #(s)
            self.tau_rev = 5  #(s)

            #Interaction parameters
            self.social_weight = 1.0 #1.0 #Turning responsiveness parameter (alpha) #(no units)
            self.r_repulsion = 100 #200 # #Repulsion zone #(mu_m) 
            self.r_attract = 800 #800 #1000 #Atractiong zone #(mu_m)

            #Inclue the beta and extra parameters of the model %With this implementation we can only simulate two types of worms.
            self.b11 = 1.0
            self.b12 = 1.0
            self.b21 = 1.0
            self.b22 = 1.0



########################################################################################################################################
#### MAIN MODEL CODE
########################################################################################################################################


def wormix_simulation_model(model_parameters):

      #Main model
    
    #---------------------------
    # Input parameters / Total 18 parameters
    #---------------------------
    numworms = model_parameters.num_worms #Number of particles 
    numsteps = model_parameters.num_steps #Total number of steps
    dt = model_parameters.dt #integration time step
    
    #Do number of owrms 1 and number of worms 2
    num_worms_1 = model_parameters.num_worms_1
    num_worms_2 = model_parameters.num_worms_2

    #Arena size
    Lx = model_parameters.Lx
    Ly = model_parameters.Ly
    #L = 50 #Arena size
    
    #Speed dynamics
    tau_s = model_parameters.tau_s
    mu_s = model_parameters.mu_s
    D_s = model_parameters.D_s
    
    mu_0 = model_parameters.mu_0 #Density dependent velocity
    mu_d = model_parameters.mu_d #Density dependent velocity
    mu_c = model_parameters.mu_c #Density dependent velocity

    #Diffusive turning with drift
    tau_psi = model_parameters.tau_psi
    D_psi = model_parameters.D_psi

    #Forward and reverse turns
    tau_fwd = model_parameters.tau_fwd
    tau_rev = model_parameters.tau_rev

    #Interaction parameters
    social_weight = model_parameters.social_weight #Turning responsiveness parameter (alpha)
    r_repulsion = model_parameters.r_repulsion #Repulsion zone 
    r_attract = model_parameters.r_attract #Atractiong zone

    #Beta parameter
    b11, b12, b21, b22 = model_parameters.b11, model_parameters.b12, model_parameters.b21, model_parameters.b22 #Include these parameters
    b11_matrix = b11 * np.ones((num_worms_1,num_worms_1)) 
    b12_matrix  = b12 * np.ones((num_worms_1,num_worms_2)) 
    b21_matrix  = b21 * np.ones((num_worms_2,num_worms_1)) 
    b22_matrix  = b22 * np.ones((num_worms_2,num_worms_2)) 

    beta_matrix = np.block([[b11_matrix, b12_matrix],
                        [b21_matrix, b22_matrix]])
    


    #---------------------------
    # Initialize positions / etc.
    #---------------------------

    all_particles = np.zeros([numsteps, numworms, 7])


    ###############
    #Initialize positions, direction and speed
    [startxpositions,startypositions]=[Lx*np.random.rand(numworms),Ly*np.random.rand(numworms)]
    startangles = 2*np.pi*np.random.rand(numworms)-np.pi
    startspeeds = np.ones([numworms])
    speed = startspeeds
    ###################

    #Initialize start particles
    start_particles = np.transpose([startxpositions, # x (Position x)
                                startypositions, # y (Position y)
                                startspeeds*np.cos(startangles), # vx (Veloticy x)
                                startspeeds*np.sin(startangles), # vy (Velocity y)
                                startspeeds, # speed
                                startangles, # angle (Then we can compute the orientation)
                                np.zeros([numworms]),#angular velocity (
                                ])

    #Structures to initalizate the data
    all_particles[0] = start_particles
    current_particles = start_particles

    # for optimizing running times and making code easier: (Indexed )
    ind_x, ind_y, ind_vx, ind_vy, ind_spd, ind_ang, ind_angvel  = np.arange(7) #Parameter indexex
    ind_worm = np.arange(numworms) #Worm indexes

    ####################
    #Initialize angles for reverals
    startangle_forward_A0 = np.zeros([numworms])
    startangle_reverse_A1 = np.pi*np.ones([numworms])
    start = np.random.choice(np.concatenate([startangle_forward_A0,startangle_reverse_A1]), numworms, replace=False)

    #Initialize directions and Mu vector 
    direction = np.zeros([numworms])
    mu = np.zeros([numworms])

    for i in range(len(start)):
        if start[i]>np.pi/2.:
            direction[i] = -1
            mu[i]= 1/tau_rev
        else:
            direction[i] = 1
            mu[i] = 1/tau_fwd
            

    states=[0,np.pi] #A0 and A1
    ####################

    #Unitialize times
    tau = -np.log(1-np.random.rand(numworms))/(mu) #Times
    turning_accum = tau



     ############################
    #---------------------------
    # Main Loop
    #---------------------------
    ###########################


    for t in range(1,numsteps):
        
        ##################
        # Zona model interactions #Repulsion - Atraction
        ##################

        #MIX interactions #Vectorized
        diff = diffs_periodic_vectorized(current_particles,Lx,Ly)
        cm = getModelDirections_vectorized(beta_matrix,numworms,diff,r_repulsion,r_attract)
        cmdirs = cm

        #Compute social torque
        vxhat, vyhat = [np.cos(current_particles[:,ind_ang]), np.sin(current_particles[:,ind_ang])]  
        socialtorque = social_weight*(vxhat*cmdirs[:,1]-vyhat*cmdirs[:,0])
        
        ##################
        # Speed dynamics
        # The speed of each individual is represented bia an Ornstein-Uhlenbeck stochastic process
        ################## 

        ###
        # Initialize matrices to store the count of neighbors by type
        num_neighbors_type1_type1 = np.zeros(num_worms_1)
        num_neighbors_type1_type2 = np.zeros(num_worms_1)
        num_neighbors_type2_type1 = np.zeros(num_worms_2)
        num_neighbors_type2_type2 = np.zeros(num_worms_2)

        # Calculate distances and apply masks
        distances = diff[:, :, 2]
        np.fill_diagonal(distances, np.inf)  # Ensure no self-interaction

        # Create masks for interaction zones
        in_attraction_zone = distances <= r_attract

        # Calculate neighbors of each type
        num_neighbors_type1_type1 = np.sum(in_attraction_zone[:num_worms_1, :num_worms_1], axis=1)
        num_neighbors_type1_type2 = np.sum(in_attraction_zone[:num_worms_1, num_worms_1:], axis=1)
        num_neighbors_type2_type1 = np.sum(in_attraction_zone[num_worms_1:, :num_worms_1], axis=1)
        num_neighbors_type2_type2 = np.sum(in_attraction_zone[num_worms_1:, num_worms_1:], axis=1)

        # Local density calculations when beta = 1
        local_density_1 = (
            (b11 * num_neighbors_type1_type1) +
            (b12 * num_neighbors_type1_type2)
        ) / np.pi*(r_attract**2)

        local_density_2 = (
            (b21 * num_neighbors_type2_type1) +
            (b22 * num_neighbors_type2_type2)
        ) /  np.pi*(r_attract**2)

        # Compute the exponential decay of speed modulated by beta parameters
        mu_s_1 = mu_0[0:num_worms_1] * np.exp(-local_density_1 * mu_d[0:num_worms_1] * 10000) + mu_c[0:num_worms_1]
        mu_s_2 = mu_0[num_worms_1:numworms] * np.exp(-local_density_2 * mu_d[num_worms_1:numworms] * 10000) + mu_c[num_worms_1:numworms]

        # Combine the decayed speeds into a single array
        mu_s = np.concatenate([mu_s_1, mu_s_2])

        # Calculate speed with the exponential decay and Wiener noise
        W = np.random.normal(0, 1, numworms)  # Wiener noise
        speed = speed + (1.0 / tau_s) * (mu_s - speed) * dt + np.sqrt(2 * D_s) * np.sqrt(dt) * W
        speed = np.abs(speed)

        ##################
        # Difusive turning with drift
        ##################

        W = np.random.normal(0,1,numworms)
        
        #Worm like - Antonio's paper (Includes Social torque)
        #current_particles[:, ind_ang] = current_particles[:, ind_ang]+(socialtorque + k_psi)*dt+np.sqrt(2*D_psi)*np.sqrt(dt)*W
        
        #Fish like (Jacob Paper)
        angvel = current_particles[:,ind_angvel] + (1.0/tau_psi)*(socialtorque - current_particles[:,ind_angvel])*dt + np.sqrt(2*D_psi)*np.sqrt(dt)*W
        current_particles[:, ind_ang] = normAngle(current_particles[:,ind_ang] + dt*angvel)
        
        ###################

        #INCLUDE REVERSALS ###
        ##################
        # Forward and reverse turn
        # Two state-process ('a random telegraph process') in which  the distributions of forward and reverse run intervals (T_fwd and T_rev) are completely
        # determined by a single sime constant (tau_fwd and tau_rev respectively). #update ind_angles for each particle
        ##################
        
        sim_time = t*dt
        #print(sim_time)
        
        for i in range(numworms):

                if turning_accum[i] < sim_time: #Telegraph process

                    turning_accum[i] += -np.log(1-np.random.rand())/(mu[i]) #Select new random change time
        
                    #print(sim_time,start,direction,1/mu)
                    
                    #Change directions / mu / and angle
                    if start[i] == states[0]:
                        
                        #ang = 0 #Direction (angle)  
                        ang = np.pi #Each time we change state should we change the angle?? Yes
                        start[i] = states[1] #Reversal
                        direction[i] = direction[i]*(-1) #Change direction
                        mu[i] = 1/tau_rev #Change mu
                        
                    else: 
        
                        ang = np.pi #Direction (angle) Should change for each particle #Change of directions
                        start[i] = states[0] #No reversal
                        direction[i] = direction[i]*(-1)
                        mu[i] = 1/tau_fwd #Change mu
                        
                        
                    current_particles[i, ind_ang] = current_particles[i, ind_ang] + ang #Update angle
        

        ###################
        #Update veloctiy
        current_particles[:, ind_vx] = speed * np.cos(current_particles[:, ind_ang]) 
        current_particles[:, ind_vy] = speed * np.sin(current_particles[:, ind_ang])
        
        #Update positions (mod for correcting for boundary conditions)
        current_particles[:, ind_x] =  np.mod(current_particles[:, ind_x] + current_particles[:, ind_vx] * dt, Lx)
        current_particles[:, ind_y] =  np.mod(current_particles[:, ind_y] + current_particles[:, ind_vy] * dt, Ly)

        #Save the results for each time step
        all_particles[t] = current_particles

    return all_particles