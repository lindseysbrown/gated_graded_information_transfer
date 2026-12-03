# -*- coding: utf-8 -*-
"""
Created on Thu Apr 21 11:53:49 2022

@author: lindseyb
"""

import numpy as np
from scipy.integrate import odeint
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
matplotlib.rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
matplotlib.rcParams.update({'font.size': 18})
import matplotlib.pyplot as plt

widths = [3, 5, 7]

for width in widths:

    #parameters
    a = .014#float(arguments[0]) #decay, with overlap = .03 vs. no overlap 1
    b = .003 #self excitation, with overlap = .02 vs. no overlap .2
    c = a #excitation from other neurons in the same population, needs this relationship
    e = a-b #inhibition from neuron at same location in opposite population, needs this relationship
    f  = .2
    P0 = 40
    baseline = 10
    T = 300 #meets threshold
    externalI = .25 #signal above threshold that will set baseline for integrating around, with overlap I = 1

    motionon = 0
    #initialize neural chains (for weird historic reasons there's 17)
    #first 17 neurons in the solution are left population, next 17 is right population
    neurons = 10

    #set up connection matrix
    W = b*np.identity(neurons*2)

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

    sigma = 1.5

    def gauss_connect(d, sigma): #gaussian connectivity dependent on distance
        return np.exp(-.5*d**2/sigma**2)
    
    for i in range(neurons):
        #connections within width w
        for j in range(neurons):
            if j!=i:
                if np.abs(i-j)<(width+1): #tuned for less than characteristic width
                    W[i, j] = c
                    W[i+neurons, j+neurons]=c
                else: #gaussian decay beyond characteristic width
                    d = np.abs(i-j)-width
                    W[i, j] = c*gauss_connect(d, sigma)
                    W[i+neurons, j+neurons] = c*gauss_connect(d, sigma)
        #inhibitory connections
        W[i+neurons, i] = -e
        W[i, i+neurons] = -e



    def P_saccadeandpursuit(t):
        pos = np.zeros((neurons, ))
        if t<saccade_start:
            i0 = 0 # initial position
        if (t>saccade_start) and (t<spursuit_start):
            #rapid position sweep
            saccade_end = saccade_start+20
            diff = (saccade_end - saccade_start)/10
            i0 = min(int(np.floor(t-saccade_start)/diff), 9) 
        elif (t>spursuit_start) and (t<spursuit_end): 
            diff = (spursuit_end - spursuit_start)/10
            i0 = 9 - int(np.floor(t-spursuit_start)/diff)
        else:
            i0 = 0
        pos[i0] = T+externalI
        return np.concatenate((pos, pos))

    def I_saccadeandpursuit(t, coh1, coh2):
        if coh1>0:
            Lweight1 = coh1
            Lweight2 = coh2
            Rweight1 = 0
            Rweight2 = 0
        else:
            Lweight1 = 0
            Rweight1 = np.abs(coh1)
            Lweight2 = 0
            Rweight2 = np.abs(coh2)
        if t>100 and t<180: #100 ms to settle
            IL = Lweight1*np.ones((neurons,))+motionon
            IR = Rweight1*np.ones((neurons,))+motionon
        elif t>3000 and t<3080:
            IL = Lweight2*np.ones((neurons,))+motionon
            IR = Rweight2*np.ones((neurons,))+motionon
        else:
            IL = np.zeros((neurons, ))
            IR = np.zeros((neurons,))
        return np.concatenate((IL, IR))


    def simulate(I, coh1, coh2, P, tmax):
        #reset simulation
        Lchain = np.zeros((neurons,))
        Rchain = np.zeros((neurons,))
        
        global pursuit_start
        global pursuit_end
        global saccade_start
        global spursuit_start
        global spursuit_end    

        pursuit_start = 1080+np.random.uniform(low=-25, high = 25)
        pursuit_end = 1890+np.random.uniform(low=-25, high = 25)
        saccade_start = 780+np.random.uniform(low=-25, high = 25)
        spursuit_start = 1550+np.random.uniform(low=-25, high = 25)
        spursuit_end = 2300+np.random.uniform(low=-25, high = 25)
        
        
        
        Lchain[0] = baseline
        Rchain[0] = baseline
        
        def chain(y, t): #differential equation for all neurons
            dydt = -a*y+np.maximum(W@y+P(t)+f*I(t, coh1, coh2)-T, 0)
            return dydt

        y0 = np.concatenate((Lchain, Rchain))
        
        t = np.linspace(0, tmax, 10*tmax+1)
        
        sol = odeint(chain, y0, t, hmax=1)
        return sol

    cohs = [-.64, -.32, -.16, -.08, -.04, -0.0000000000001, 0.0000000000001, .04, .08, .16, .32, .64]
    leaderpursuit = {}
    followerpursuit = {}
    followerunsumpursuit = {}

    leadersp = {}
    followersp = {}
    followerunsumsp = {}

    reps = 200 

        
    for c1 in cohs:
        if c1>0:
            cohs2 = [c for c in cohs if c>=0]
        elif c1<0:
            cohs2 = [c for c in cohs if c<=0]
        else:
            cohs2 = [c for c in cohs]
        sols = np.zeros((len(cohs2)*reps, 37801, 20))
        for i, c2 in enumerate(cohs2):
            for r in range(reps):
                #print('Saccade and Pursuit'+str(r))
                if np.abs(c2)<.01:
                    c2 = 0
                if np.abs(c1)<.01:
                    solsp = simulate(I_saccadeandpursuit, 0, c2, P_saccadeandpursuit, 3780)
                else:
                    solsp = simulate(I_saccadeandpursuit, c1, c2, P_saccadeandpursuit, 3780)
                sols[i*reps+r] = solsp

        leadersp[c1] = np.mean(sols, axis = 0)[:, 0]
        followersp[c1] = np.sum(np.mean(sols, axis=0)[:, 1:10], axis = 1)   
        followerunsumsp[c1] = np.mean(sols, axis=0)[:, 1:10]

    leadercorrsp = np.zeros((1, 3780))
    followercorrsp = np.zeros((9, 3780))

    alltrialslead = leadersp[cohs[0]]
    alltrialsfollow = followerunsumsp[cohs[0]]



    #make the lineplots
    colors = {-.64:'#0D8140', -.32:'#11B24D', -.16:'#52BA66', -.08:'#6DC497', -.04:'#A1D7C5', -0.0000000000001:'#D1E8C5', 0.0000000000001:'#FCF9CE', .04:'#FBF39C', .08:'#FEE681', .16:'#FFCC67', .32:'#F8991D', .64:'#ED1F24'}

    #plots at each event point for saccade pursuit task
    #P1 on
    plt.figure()
    for c in cohs:
        plt.plot(leadersp[c], label = c, color = colors[c])
    plt.title('Saccade and Pursuit Leaders')
    plt.xticks([1000, 3000, 5000], ['p1', '-', '-'])
    plt.xlim([500, 5000])
    plt.ylim([-1, 34])
    plt.savefig(str(width)+'_SoftSweep70mssaccpursuit1-leaders-jitter.pdf')

    plt.figure()
    for c in cohs:
        plt.plot(followersp[c], label = c, color = colors[c])
    plt.title('Saccade and Pursuit Followers')
    plt.xticks([1000, 3000, 5000], ['p1', '-', '-'])
    plt.xlim([500, 5000])
    plt.ylim([-1, 34])
    plt.savefig(str(width)+'_SoftSweep70mssaccpursuit1-followers-jitter.pdf')

    #saccade
    plt.figure()
    for c in cohs:
        plt.plot(leadersp[c], label = c, color = colors[c])
    plt.title('Saccade and Pursuit Leaders')
    plt.xticks([5800, 7800, 9800], ['-', 'saccade', '-'])
    plt.xlim([5500, 10300])
    plt.ylim([-1, 34])
    plt.savefig(str(width)+'_SoftSweep70mssaccpursuit2-leaders-jitter.pdf')

    plt.figure()
    for c in cohs:
        plt.plot(followersp[c], label = c, color = colors[c])
    plt.title('Saccade and Pursuit Followers')
    plt.xticks([5800, 7800, 9800], ['-', 'saccade', '-'])
    plt.xlim([5500, 10300])
    plt.ylim([-1, 34])
    plt.savefig(str(width)+'_SoftSweep70mssaccpursuit2-followers.pdf')

    #pursuit
    plt.figure()
    for c in cohs:
        plt.plot(leadersp[c], label = c, color = colors[c])
    plt.title('Saccade and Pursuit Leaders')
    plt.xticks([13500, 15500, 17500], ['-', 'pursuit', '-'])
    plt.xlim([12500, 18500])
    plt.ylim([-1, 34])
    plt.savefig(str(width)+'_SoftSweep70mssaccpursuit3-leaders-jitter.pdf')

    plt.figure()
    for c in cohs:
        plt.plot(followersp[c], label = c, color = colors[c])
    plt.title('Saccade and Pursuit Followers')
    plt.xticks([13500, 15500, 17500], ['-', 'pursuit', '-'])
    plt.xlim([12500, 18500])
    plt.ylim([-1, 34])
    plt.savefig(str(width)+'_SoftSweep70mssaccpursuit3-followers-jitter.pdf')

    #resumed fixation
    plt.figure()
    for c in cohs:
        plt.plot(leadersp[c], label = c, color = colors[c])
    plt.title('Saccade and Pursuit Leaders')
    plt.xticks([19000, 21000, 23000, 25000, 27000], ['-', '-', 'resume fix', '-', '-'])
    plt.xlim([19000, 27000])
    plt.ylim([-1, 34])
    plt.savefig(str(width)+'_SoftSweep70mssaccpursuit4-leaders-jitter.pdf')

    plt.figure()
    for c in cohs:
        plt.plot(followersp[c], label = c, color = colors[c])
    plt.title('Saccade and Pursuit Followers')
    plt.xticks([19000, 21000, 23000, 25000, 27000], ['-', '-', 'resume fix', '-', '-'])
    plt.xlim([19000, 27000])
    plt.ylim([-1, 34])
    plt.savefig(str(width)+'_SoftSweep70mssaccpursuit4-followers-jitter.pdf')

    #P2 on
    plt.figure()
    for c in cohs:
        plt.plot(leadersp[c], label = c, color = colors[c])
    plt.title('Saccade and Pursuit Leaders')
    plt.xticks([28000, 30000, 32000, 34000], ['-', 'p2', '-', '-'])
    plt.xlim([28000, 34000])
    plt.ylim([-1, 34])
    plt.savefig(str(width)+'_SoftSweep70mssaccpursuit5-leaders-jitter.pdf')

    plt.figure()
    for c in cohs:
        plt.plot(followersp[c], label = c, color = colors[c])
    plt.title('Saccade and Pursuit Followers')
    plt.xticks([28000, 30000, 32000, 34000], ['-', 'p2', '-', '-'])
    plt.xlim([28000, 34000])
    plt.ylim([-1, 34])
    plt.savefig(str(width)+'_SoftSweep70mssaccpursuit5-followers-jitter.pdf')

