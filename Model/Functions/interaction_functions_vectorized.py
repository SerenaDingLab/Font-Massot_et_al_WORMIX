#Functions for social interactions
#Vectorized (to be faster)

#Import functions 
import numpy as np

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

#def getdiffs(self,ptcls):
#    return diffs_periodic(ptcls,self.xsize,self.ysize)

#CHATGPT VECTORIZED FuNCTION
def getCouzinModelDirVectorized(neighbors, focusangle, r_r, r_o, r_a, viewingzone, usealign=False):
    mixsocialzone = (r_a == r_o)
    alignmult = int(usealign)
    
    # Calculate relative angle and distance to all neighbors
    relative_positions = neighbors[:, 0:2]
    distances = neighbors[:, 2]
    angles = focusangle - np.arctan2(relative_positions[:, 1], relative_positions[:, 0])
    
    # Determine visibility based on viewing zone
    visible = (np.cos(angles) > np.cos(viewingzone)) & (distances > 0)
    
    # Zones
    in_repulsion_zone = (distances <= r_r) & visible
    in_orientation_zone = (distances <= r_o) & visible & ~in_repulsion_zone
    in_attraction_zone = ((distances <= r_a) & visible & ~(in_repulsion_zone | in_orientation_zone)) | (mixsocialzone & in_orientation_zone)
    
    # Direction vectors for each zone, adapting Vlen to handle 2D vectors in an array
    repulsion_dir = -np.sum(relative_positions[in_repulsion_zone] / distances[in_repulsion_zone, None], axis=0)
    orientation_vel = neighbors[:, 3:5][in_orientation_zone]
    orientation_speeds = np.sqrt(np.sum(np.square(orientation_vel), axis=1))
    orientation_dir = np.sum((orientation_vel.T / orientation_speeds).T * np.sign(np.cos(orientation_vel)), axis=0)
    attraction_dir = np.sum(relative_positions[in_attraction_zone] / distances[in_attraction_zone, None], axis=0)
    
    # Determine the new direction
    if np.any(in_repulsion_zone):
        newdir = repulsion_dir
    else:
        newdir = alignmult * orientation_dir + attraction_dir
    
    # Normalize the new direction using the provided Vlen definition
    vlennewdir = np.sqrt(newdir[0]**2 + newdir[1]**2)
    if vlennewdir > 0:
        newdir = newdir / vlennewdir
    
    return newdir


###############
# multiplication factors for weighting, when summing over particles.
#self.
    
# Model function, to get zonal desired direction

def getModelDirections_vectorized_beta(numparticles,diff,r_repulsion,r_align,r_attract,usealign=False):
    
    socialmult = np.ones((numparticles,numparticles)) 
    alignmult = int(usealign)

    # keep these as single numbers, or add a dimension if they are a single array. (make for proper element-wise comparison)
    float_or_int = lambda x:  (type(x)==float)|(type(x)==int)
    r_r = r_repulsion if float_or_int(r_repulsion) else np.array(r_repulsion)[:,np.newaxis]
    r_a = r_attract if float_or_int(r_attract) else np.array(r_attract)[:,np.newaxis]
    r_o = r_align if float_or_int(r_align) else np.array(r_align)[:,np.newaxis]

    mixsocialzone = np.all(r_a == r_o)

    # Initialize arrays
    repdir = np.zeros((numparticles, 2))
    aligndir = np.zeros((numparticles, 2))
    attractdir = np.zeros((numparticles, 2))
    numrep = np.zeros(numparticles, dtype=int)

    # Calculate rotated coordinates and other required quantities for all particles
    distances = diff[:, :, 2]
    np.fill_diagonal(distances, np.inf)

    # Zones
    in_repulsion_zone = (distances <= r_r)
    in_orientation_zone = (distances <= r_o) 
    in_attraction_zone = (distances <= r_a) 
    if not mixsocialzone:
        in_attraction_zone &= (distances > r_o)

    # Repulsion
    repulsion_contrib = -diff[:, :, 0:2] / distances[:, :, np.newaxis]
    repdir = np.sum(repulsion_contrib * in_repulsion_zone[:, :, np.newaxis], axis=1)
    numrep = np.sum(in_repulsion_zone, axis=1)
    
    # Alignment
    vlen_diff = np.linalg.norm(diff[:, :, 3:5], axis=2)
    vlen_diff[vlen_diff == 0] = np.inf
    valid_alignment = (vlen_diff > 0) & in_orientation_zone
    alignment_contrib = socialmult[:, :, np.newaxis] * diff[:, :, 3:5] / vlen_diff[:, :, np.newaxis]
    aligndir = np.sum(alignment_contrib * valid_alignment[:, :, np.newaxis], axis=1)

    # Attraction
    attraction_contrib = socialmult[:, :, np.newaxis] * diff[:, :, 0:2] / distances[:, :, np.newaxis]
    attractdir = np.sum(attraction_contrib * in_attraction_zone[:, :, np.newaxis], axis=1)

    # Determine new direction for each particle
    newdir = np.zeros((numparticles, 2))

    for i in range(numparticles):
        if numrep[i] > 0:
            newdir[i] = repdir[i]
            
        else:
            newdir[i] = alignmult * aligndir[i] + attractdir[i]
            
        vlennewdir = np.linalg.norm(newdir[i])
        if vlennewdir > 0:
            newdir[i] /= vlennewdir

    return newdir

def getModelDirections(self,diff,angles):
    # just use the optimized function for all

    # keep these as single numbers, or add a dimension if they are a single array. (make for proper element-wise comparison)
    float_or_int = lambda x:  (type(x)==float)|(type(x)==int)
    r_r = self.r_repulsion if float_or_int(self.r_repulsion) else np.array(self.r_repulsion)[:,np.newaxis]
    r_a = self.r_attract if float_or_int(self.r_attract) else np.array(self.r_attract)[:,np.newaxis]
    r_o = self.r_align if float_or_int(self.r_align) else np.array(self.r_align)[:,np.newaxis]
    
    mixsocialzone = np.all(r_a == r_o)

    # Initialize arrays
    repdir = np.zeros((self.numparticles, 2))
    aligndir = np.zeros((self.numparticles, 2))
    attractdir = np.zeros((self.numparticles, 2))
    repspeed = np.zeros(self.numparticles)
    socialspeed = np.zeros(self.numparticles)
    numrep = np.zeros(self.numparticles, dtype=int)

    # Calculate rotated coordinates and other required quantities for all particles
    xrot = np.cos(-angles)
    yrot = np.sin(-angles)
    rotation_matrices = np.array([[xrot, -yrot], [yrot, xrot]]).swapaxes(2,0).swapaxes(1,2)
    coords_rotated = np.einsum('ijk,ilk->ijl', diff[:, :, 0:2], rotation_matrices)
    distances = diff[:, :, 2]
    np.fill_diagonal(distances, np.inf)
    viewing_angles = angles[:, np.newaxis] - np.arctan2(diff[:, :, 1], diff[:, :, 0])
    in_viewing_zone = (np.cos(viewing_angles) > np.cos(self.viewingzone)) & (distances > 0)

    # Zones
    in_repulsion_zone = (distances <= r_r) & in_viewing_zone
    in_orientation_zone = (distances <= r_o) & in_viewing_zone
    in_attraction_zone = (distances <= r_a) & in_viewing_zone
    if not mixsocialzone:
        in_attraction_zone &= (distances > r_o)

    # Repulsion
    repulsion_contrib = -diff[:, :, 0:2] / distances[:, :, np.newaxis]
    repdir = np.sum(repulsion_contrib * in_repulsion_zone[:, :, np.newaxis], axis=1)
    numrep = np.sum(in_repulsion_zone, axis=1)
    repspeed = np.sum(-coords_rotated[:, :, 0] * in_repulsion_zone, axis=1)

    # Alignment
    vlen_diff = np.linalg.norm(diff[:, :, 3:5], axis=2)
    vlen_diff[vlen_diff == 0] = np.inf
    valid_alignment = (vlen_diff > 0) & in_orientation_zone
    alignment_contrib = self.socialmult[:, :, np.newaxis] * diff[:, :, 3:5] / vlen_diff[:, :, np.newaxis]
    aligndir = np.sum(alignment_contrib * valid_alignment[:, :, np.newaxis], axis=1)

    # Attraction
    attraction_contrib = self.socialmult[:, :, np.newaxis] * diff[:, :, 0:2] / distances[:, :, np.newaxis]
    attractdir = np.sum(attraction_contrib * in_attraction_zone[:, :, np.newaxis], axis=1)

    # Speed adjustment in social zones
    dxrot = np.abs(coords_rotated[:, :, 0])
    if mixsocialzone:
        social_zone = (dxrot > r_r) & (dxrot <= r_a) & in_attraction_zone
    else:
        social_zone = (dxrot <= r_a) & (dxrot > r_o) & in_attraction_zone
    socialspeed = np.sum(coords_rotated[:, :, 0] * social_zone, axis=1)

    # Determine new direction and speed for each particle
    newdir = np.zeros((self.numparticles, 2))
    dspeed = np.zeros(self.numparticles)
    for i in range(self.numparticles):
        if numrep[i] > 0:
            newdir[i] = repdir[i]
            mult = self.speed_decelaccelweights[int(repspeed[i] > 0)]
            dspeed[i] = self.speedzoneweights[0] * np.sign(repspeed[i]) * mult
        else:
            newdir[i] = aligndir[i] + attractdir[i]
            mult = self.speed_decelaccelweights[int(socialspeed[i] > 0)]
            dspeed[i] = self.speedzoneweights[1] * np.sign(socialspeed[i]) * mult

        vlennewdir = np.linalg.norm(newdir[i])
        if vlennewdir > 0:
            newdir[i] /= vlennewdir

    return newdir, dspeed   