# -*- coding: utf-8 -*-
"""
Created on Fri Jul 24 13:24:52 2026

@author: lindseyb
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint

import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
matplotlib.rc('font',**{'family':'sans-serif','sans-serif':['Arial']})

scale = .2

#set up parameters
a = 1*scale #decay rate
w0 = .12 #parameterization of within layer cosine connectivity
w1 = -1 #parameterization of within layer cosine connectivity


global pursuit_start
global pursuit_end
global saccade_start
global spursuit_start
global spursuit_end
pursuit_start = 1080
pursuit_end = 1890
saccade_start = 780
spursuit_start = 1550
spursuit_end = 2300

#activation function
def F(x):
    return 25*.5*(1+np.tanh(x*scale))

neurons = 20

#set up synaptic weights
def phi(i):
    return i*2*np.pi/neurons

bump = np.zeros((neurons, neurons)) #matrix for synaptic weights within a layer, used for block structure
for i in range(neurons):
    for j in range(neurons):
        bump[i, j] = w0*(np.cos(phi(i)-phi(j))+w1)

W = bump

def Iv(t, C, v):
    '''
    calculate external input to the ring
    t: position
    C: current state of the ring
    v: velocity
    '''
    if v(t, C)<0: 
        I = np.roll(C, -1)-.5*np.roll(C, 1) #excitatory input to each neuron from its left neighbor and inhibition from its right neighbor
    elif v(t, C)>0:
        I = np.roll(C, 1)-.5*np.roll(C, -1)
    else:
        I = np.zeros((neurons,)) 
    return np.abs(v(t,C))*I

def simulate(v, tmax):
    '''
    simulate a trial of duration tmax with velocity signals at each time given by the function v
    '''
    #reset simulation
    Cring = np.zeros((neurons,))
    
    #initialize bump to the center of the first position layer
    Cring[5] = 8
    Cring[4] = 6
    Cring[6] = 6
    
    

    def ring(y, t):
        '''
        differential equation for evolution of the bump attractor
        '''
        
        dydt = -a*y+F(bump@y+Iv(t, y, v))
        return dydt
    
    y0 = Cring
    t = np.linspace(0, tmax, 10*tmax+1)
    
    sol = odeint(ring, y0, t, hmax=.1)#numerically integrate the solution using scipy.odeint

    return sol, t

def v_pursuitonly(t, y): #eye velocity signals during the pursuit only version
    if t<pursuit_start:
        return 0
    if t<pursuit_end:
        return .008
    return 0
    
def v_saccadeandpursuit(t, y): #eye velocity signals during the saccade and pursuit version
    if t<saccade_start:
        return 0
    if t<saccade_start+20:
        return .8
    if t<spursuit_start:
        return 0
    if t<spursuit_end:
        return -.008
    return 0
    

sol_pursuitonly, t_pursuitonly = simulate(v_pursuitonly, 3230) #simulate pursuit
sol_saccadeandpursuit, t_saccadeandpursuit = simulate(v_saccadeandpursuit, 3780) #simulate saccade and pursuit
    
plt.figure()
plt.imshow(sol_pursuitonly.T, interpolation = 'None', aspect = 'auto', origin = 'lower', vmin = -50, vmax = 50)
plt.ylim([0,19.01])
plt.yticks([5, 14], ['center', 'target'])
plt.xticks([0, 10800, 18900], ['start', 'pursuit_start', 'pursuit_end'])
plt.axvline(10800, color = 'k', linestyle = '--', linewidth = 1)
plt.axvline(18900, color = 'k', linestyle = '--', linewidth = 1)
plt.ylabel('neuron')
plt.xlabel('time')
plt.savefig('GatingBumpHeatmapPursuitOnly.pdf')

plt.figure()
plt.imshow(sol_saccadeandpursuit.T, interpolation = 'None', aspect = 'auto', origin = 'lower', vmin = -50, vmax = 50)
plt.ylim([0,19.01])
plt.yticks([5, 14], ['center', 'target'])
plt.xticks([0, 7800, 15500, 23000], ['start', 'saccade', 'pursuit_start', 'pursuit_end'])
plt.axvline(7800, color = 'k', linestyle = '--', linewidth = 1)
plt.axvline(15500, color = 'k', linestyle = '--', linewidth = 1)
plt.axvline(23000, color = 'k', linestyle = '--', linewidth = 1)
plt.ylabel('neuron')
plt.xlabel('time')
plt.savefig('GatingBumpHeatmapSaccPursuit.pdf')


