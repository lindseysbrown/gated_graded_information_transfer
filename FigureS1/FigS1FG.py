# -*- coding: utf-8 -*-
"""
Created on Thu Apr 21 11:53:49 2022

@author: lindseyb
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
import pandas as pd

import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
matplotlib.rc('font',**{'family':'sans-serif','sans-serif':['Arial']})


trialdata = pd.read_pickle('trialdata.pkl') #file containing data for set of trials with positions of left and right cues on each trial

#parameters
a = 1 #decay rate
b = .2 #self-excitation
c = a #feedforward excitation
e = a-b #mutual inhibition
P0 = 20 #position width
baseline = 0 #starting value
T = 300 #threshold
externalI = 10 #external drive

#initialize neural rings
neurons = 17

#set up connection matrix
W = b*np.identity(neurons*2)

for i in range(1, neurons):
    #feedfoward connections
    W[i, i-1] = c
    W[i+neurons, i-1+neurons] = c
    
    #local feedbackward connections
    W[i-1, i] = c
    W[i-1+neurons, i+neurons] = c

for i in range(neurons):
    #inhibitory connections
    W[i+neurons, i] = -e
    W[i, i+neurons] = -e


def P(t):
    '''
    Position gating signal, equal to T+externalI when neuron is active, assuming constant velocity
    '''
    
    #remap t for teleport
    if t>80 and t<130:
        t = t+50
    elif t>130 and t<180:
        t = t-50
    else:
        t=t
    
    pos = np.zeros((neurons,))
    i0 = int(np.floor(t/P0)) #determine which neuron is currently active
    pos[i0] = T+externalI
    return np.concatenate((pos, pos))

def I(t, Lcues, Rcues):
    '''
    External input drive from cues, that contribute a square pulse if a cue occurs within .5cm of the current position

    ===INPUTS===
    t: current position
    Lcues: list of positions at which left towers occur
    Rcues: list of positions at which right towers occur
    '''
    #remap t for teleport
    if t>80 and t<130:
        t = t+50
    elif t>130 and t<180:
        t = t-50
    else:
        t=t    
    
    Lcue = np.abs(t-Lcues)
    if min(Lcue)<.5:
        IL = 2*np.ones((neurons,)) #f=2, strength of synaptic connection
    else:
        IL = np.zeros((neurons,))
    Rcue = np.abs(t-Rcues)
    if min(Rcue)<.5:
        IR = 2*np.ones((neurons,))
    else:
        IR = np.zeros((neurons,))    
    return np.concatenate((IL, IR)) #concatenate inputs to left chain and inputs to right chain

def simulate(Lcues, Rcues):
    '''
    Simulate a single trial for a set of input towers

    ===INPUTS===
    Lcues: list of positions at which left towers occur
    Rcues: list of positions at which right towers occur

    '''
    #reset simulation
    Lchain = np.zeros((neurons,))
    Rchain = np.zeros((neurons,))
    
    #initialize chains to baseline level
    Lchain[0] = baseline
    Rchain[0] = baseline
   
    #first 30 cm prior to cue onset
    Lcues = Lcues+30
    Rcues = Rcues+30
        
    def chain(y, t): #differential equation, Eq. (1)
        dydt = -a*y+np.maximum(W@y+P(t)+I(t, Lcues, Rcues)-T, 0)
        return dydt

    y0 = np.concatenate((Lchain, Rchain))
    
    t = np.linspace(0, 330, 3301)
    
    sol = odeint(chain, y0, t, hmax=5) #numerically integrate with scipy's odeint
    return sol

#without noise in input
alldata = np.zeros((3301, neurons*2))
lchoices = []
rchoices = []
psychometric = {}
psychometric_last50 = {}

n_trials = 250
    
for t in range(n_trials): #simulate n_trials
    Lcues = trialdata['leftcues'][t]
    Lcues = np.append(Lcues, 500) #append cue to the end to avoid empty arrays
    Rcues = trialdata['rightcues'][t]
    Rcues = np.append(Rcues, 500)
    sol = simulate(Lcues, Rcues)
    delta = len(Rcues)-len(Lcues) #final cue difference
        
    #collect all data
    alldata = np.dstack((alldata, sol))
    
    #keep track of trials for which left or right decisions were made
    wentleft = 1*(sol[-1, 16]>sol[-1, 33])
    wentright = 1*(sol[-1, 16]<sol[-1, 33])
    if wentleft:
        lchoices.append(t) 
    if wentright:
        rchoices.append(t)

    #track whether the final decision was left or right for different differences in cues    
    if delta in psychometric:
        psychometric[delta].append(wentright)
    else:
        psychometric[delta] = [wentright]
        

#calculate psychometric
psychometric.pop(0, 0)
cuediffs = sorted(psychometric.keys())
perf = [np.mean(psychometric[c]) for c in cuediffs]


plt.figure()
plt.plot(cuediffs, perf, color = 'r')
plt.axvline(0, color = 'k', linestyle=':')
plt.ylim([0, 1.01])
plt.xlabel('evidence (#R - #L)')
plt.ylabel('fraction went right')
plt.savefig('local-teleport-psych.pdf')


#remove initialized zero array        
alldata = alldata[:, :, 1:]

LCellLChoice = np.zeros((1, 3301))
LCellRChoice = np.zeros((1, 3301))

RCellLChoice = np.zeros((1, 3301))
RCellRChoice = np.zeros((1, 3301))

alldata = alldata.T #transpose for right dimensions for sequence plot

avgdata = np.mean(alldata[:, :, :], axis=0) #neurons x position

leftis = np.arange(0,17)
rightis = np.arange(17,34)

leftdata = alldata[lchoices, :, :]
rightdata = alldata[rchoices, :, :]

leftcellsleftchoice = np.mean(leftdata[:, leftis, :], axis=0)
leftcellsrightchoice = np.mean(rightdata[:, leftis, :], axis=0)

rightcellsleftchoice = np.mean(leftdata[:, rightis, :], axis=0)
rightcellsrightchoice = np.mean(rightdata[:, rightis, :], axis=0)

    
LCellLChoice = np.vstack((LCellLChoice, leftcellsleftchoice))
LCellRChoice = np.vstack((LCellRChoice, leftcellsrightchoice))

RCellLChoice = np.vstack((RCellLChoice, rightcellsleftchoice))
RCellRChoice = np.vstack((RCellRChoice, rightcellsrightchoice))

  
LCellLChoice = LCellLChoice[1:, :]
LCellRChoice = LCellRChoice[1:, :]
   
RCellLChoice = RCellLChoice[1:, :]
RCellRChoice = RCellRChoice[1:, :]
   



#nonnormalized plots
fig, ax = plt.subplots(2, 2, gridspec_kw={'width_ratios': [1, 1], 'height_ratios': [len(leftis), len(rightis)]})

v = -15
V = 15

ax[0, 0].imshow(LCellLChoice, aspect='auto', vmin = v, vmax = V, interpolation = 'none')
ax[0, 0].set_title('left choice trials')
ax[0, 0].set_ylabel('left pref.')
ax[0,0].set_xticks([])
ax[0,0].set_yticks([])

ax[0, 1].imshow(LCellRChoice, aspect='auto', vmin = v, vmax = V, interpolation = 'none')
ax[0, 1].set_title('right choice trials')
ax[0,1].set_xticks([])
ax[0,1].set_yticks([])

ax[1, 0].imshow(RCellLChoice, aspect='auto', vmin = v, vmax = V, interpolation = 'none')
ax[1, 0].set_ylabel('right pref.')
ax[1,0].set_xticks([])
ax[1,0].set_yticks([])
ax[1,0].set_xticks([300, 3300])
ax[1,0].set_xticklabels(['0', '6'])
ax[1,0].set_xlabel('time (s)')

ax[1, 1].imshow(RCellRChoice, aspect='auto', vmin = v, vmax = V, interpolation = 'none')
ax[1,1].set_xticks([])
ax[1,1].set_yticks([])
ax[1,1].set_xticks([300, 3300])
ax[1,1].set_xticklabels(['0', '6'])
ax[1,1].set_xlabel('time (s)')
plt.suptitle('NonNormalized Sequences')
plt.savefig('local-teleport-sequences.pdf')


    