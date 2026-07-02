import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize, bisect
import emcee
import corner
import os

#-------------------------------------------------------------------------------------------------
#The next portion of code is for Problem 1: Sampling from a distribution and maximum likelihood analysis
#-------------------------------------------------------------------------------------------------

def theoretical_pdf(x, alpha, x1, x2):
    #Normalised PDF f(x)=A* x^alpha
    alpha1 = alpha + 1
    C = alpha1/(x2**alpha1 - x1**alpha1) #Normalisation constant
    return C * x**alpha

def CDF(R, alpha, x1, x2):
    #Inverse CDF to generate random variables 
    alpha1 = alpha + 1
    x = (R*((x2**(alpha1))-(x1**(alpha1)))+(x1**(alpha1)))**(1/(alpha1))
    return x

def log_likelihood(N, alpha, x1, x2, x_variates):
    alpha1 = alpha + 1
    #Expression for log likelihood M
    M = (N*np.log(alpha1/((x2**(alpha1))-(x1**(alpha1))))) + (alpha*(np.sum(np.log(x_variates))))
    return M

def get_minusloglike(alpha, N, x1, x2, x_variates):
    #Function for minimising
    M = log_likelihood(N, alpha, x1, x2, x_variates)
    return -M

def uncertainty_func(alpha, N, x1, x2, M_max, x_variates):
    #Function to find roots where M drops by 0.5 from M_max
    M = log_likelihood(N, alpha, x1, x2, x_variates)
    return M - (M_max-0.5)

#Parameters
alpha = -2.35
N = 10000 #Number of samples
x1 = 1 #Lower bound
x2 = 100 #Upper bound

#Problem 1, Q1: Generate random variates
np.random.seed(16052005) #Fixed seed for reproducibility for both problem 1 and 2
R = np.random.rand(N) #Generates 10,000 random numbers from 0 to 1
x_variates = CDF(R, alpha, x1, x2)

#Problem 1, Q2 (Part 1): Histogram with 100 bins of equal width
hist_counts, bin_edges = np.histogram(x_variates, bins=100, range=(x1,x2))
bin_width = bin_edges[1] - bin_edges[0] 
bin_centers = (bin_edges[:-1]+bin_edges[1:])/2
bin_heights = (hist_counts)/(N*bin_width)
norm_error = (np.sqrt(hist_counts))/(N*bin_width) #Poisson error scales for heights

plt.figure(figsize=(10, 7))
plt.hist(x_variates, bins=100, range=(x1,x2), density=True, edgecolor='black', alpha=0.4)
plt.errorbar(bin_centers, bin_heights, yerr=norm_error, fmt='none', linewidth=2, capsize=3, ecolor='crimson', label='Poisson Error')

#Calculates and plots the theoretical line 
x_th = np.logspace(np.log10(x1), np.log10(x2), 500)
y_th = theoretical_pdf(x_th, alpha, x1, x2)
plt.plot(x_th, y_th, color='darkgreen', linewidth=2.5, linestyle='-', label='Theoretical PDF $f(x)$', zorder=2)

plt.yscale('log')
plt.xlim(x1, x2)
plt.ylim(10**-5,10**0)

plt.title(r'Normalised Histogram with linear bins ($\Delta x$ = constant)', fontsize=18)
plt.xlabel('x', fontsize=18)
plt.ylabel(r'Probability Density $f(x)$ (log scale)', fontsize=18)
plt.xticks(fontsize=18)
plt.yticks(fontsize=18)
plt.legend(fontsize=18, loc='upper right')
plt.savefig('Histogram1.png')
plt.show()

##Problem 1, Q2 (Part 2): Histogram with 100 bins of equal logarithmic width
hist_counts_log, bin_edges_log  = np.histogram(np.log10(x_variates), bins=100, range=(np.log10(x1),np.log10(x2)))
bin_width_log = bin_edges_log[1] - bin_edges_log[0]
bin_centers_log = (bin_edges_log[:-1]+bin_edges_log[1:])/2
bin_heights_log = (hist_counts_log)/(N*bin_width_log)
norm_error_log = (np.sqrt(hist_counts_log))/(N*bin_width_log)

plt.figure(figsize=(10, 7))
plt.hist(np.log10(x_variates), bins=100, range=(np.log10(x1),np.log10(x2)), density=True, edgecolor='black', alpha=0.4)
plt.errorbar(bin_centers_log, bin_heights_log, yerr=norm_error_log, fmt='none', linewidth=2, capsize=3, ecolor='red', label='Poisson Error')

#Calculates and plots the theoretical line 
y_th_log = np.linspace(np.log10(x1), np.log10(x2), 500)
x_vals_for_th = 10**y_th_log
pdf_log_th = theoretical_pdf(x_vals_for_th, alpha, x1, x2)*x_vals_for_th*np.log(10)
plt.plot(y_th_log, pdf_log_th, color='darkgreen', linewidth=2.5, linestyle='-', label=r'Theoretical PDF $f(\log_{10}x)$', zorder=2)

plt.yscale('log')

plt.title(r'Normalised Histogram with logarithmic bins ($\Delta\log_{10}x$ = constant)', fontsize=18)
plt.xlabel(r'$\log_{10}(x)$', fontsize=18)
plt.ylabel(r'Probability Density $dN/d(\log_{10}x)$', fontsize=18)
plt.xticks(fontsize=18)
plt.yticks(fontsize=18)
plt.legend(fontsize=18, loc='upper right')
plt.savefig('Histogram2.png')
plt.show()

#Problem 1, Q3: Computing Log-Likelihood for a range of alpha values
alpha_array = np.arange(-4,-1.5,0.025) #Range of alpha values to test
M_values = log_likelihood(N, alpha_array ,x1 ,x2, x_variates) #Computes M(alpha)

#Problem 1, Q4: Maximum Likelihood estimate
min_output = minimize(get_minusloglike, -2.35, args=(N, x1, x2, x_variates)) #minimises the negative log-likelihood to find alpha max
alpha_max = min_output.x[0]
M_max = (-1)*min_output.fun #Convert back to positive max likelihood
print("Most likely value of alpha is:",alpha_max)

#Problem 1, Q5: Finding the 1-sigma uncertainty
#Finding roots where log-likelihood drops by 0.5 from M_max
upper_alpha = bisect(uncertainty_func, alpha_max, -1.5, args=(N, x1, x2, M_max, x_variates))
lower_alpha = bisect(uncertainty_func, alpha_max, -4, args=(N, x1, x2, M_max, x_variates))
#Calculates asymmetric uncertainties
upper_sigma_a = upper_alpha - alpha_max
lower_sigma_a = alpha_max - lower_alpha
print("The average 1sigma uncertainty is:", (upper_sigma_a+lower_sigma_a)/2)
#Calculates how many sigma the true value is from the estimate
likely_sigma = np.abs(alpha_max - alpha)/((upper_sigma_a+lower_sigma_a)/2)
print("The most likely value of alpha is", likely_sigma,"sigma away from the input value.")

#M versus alpha plot (Q4)
plt.figure(figsize=(10, 7))
plt.subplot(1, 2, 1) #First panel: Full range view
plt.plot(alpha_array, M_values)
plt.plot(alpha_max, M_max, 'r*', markersize=10, label='Maximum')
plt.xlabel(r'Alpha ($\alpha$)', fontsize=18)
plt.ylabel(r'Log-Likelihood ($\mathcal{M}$)', fontsize=18)
plt.xticks(fontsize=18)
plt.yticks(fontsize=18)
plt.title(r'Log-Likelihood (full range)', fontsize=18)
plt.grid()
plt.legend(fontsize=16, loc='upper left')

plt.subplot(1, 2, 2) #Second panel: Zoomed in to M_max to show 1-sigma
plt.plot(alpha_array, M_values)
plt.plot(alpha_max, M_max, 'r*', markersize=10, label='Maximum')
plt.xlim(alpha_max-0.05,alpha_max+0.05)
plt.ylim(M_max-5,M_max+5)
plt.axhline(M_max - 0.5, color='gray', linestyle=':', label=r'$\mathcal{M}_{max} - 0.5$ (1$\sigma$ level)')
plt.axvline(lower_alpha, color='red', linestyle=':', label=r'1$\sigma$ uncertainty')
plt.axvline(upper_alpha, color='red', linestyle=':')
plt.xlabel(r'Alpha ($\alpha$)', fontsize=18)
plt.ylabel(r'Log-Likelihood ($\mathcal{M}$)', fontsize=18)
plt.xticks(fontsize=18)
plt.yticks(fontsize=18)
plt.title(r'Zoomed on Maximum & 1$\sigma$ Uncertainty', fontsize=18)
plt.grid()
plt.legend(fontsize=16, loc='upper left')

plt.tight_layout()
plt.savefig('M versus alpha.png')
plt.show()

#-------------------------------------------------------------------------------------------------
#The next portion of code is for Problem 2: Fitting a galaxy's luminosity profile with MCMC
#-------------------------------------------------------------------------------------------------

def I(params, r):
    gamma, alpha, r_e, n, r_b, lnI_b = params
    I_b = np.exp(lnI_b)
    b_n = (2*n)-(1/3)+(0.009876/n)
    I_dash = (I_b*(2**(-gamma/alpha)))*(np.exp(b_n*((((2**(1/alpha))*r_b)/r_e)**(1/n))))
    #Full model formula:
    I = (I_dash*((1+((r_b/r)**(alpha)))**(gamma/alpha)))*(np.exp(-b_n*((((r**(alpha))+(r_b**(alpha)))/(r_e**alpha))**(1/(alpha*n)))))
    return np.log(I)

def log_likelihood_2(params, r, data_lnL, sigma):
    model_lnI = I(params, r)
    #Chi-squared likelihood
    chi2 = np.sum(((data_lnL-model_lnI)/sigma)**2)
    return -0.5*chi2

def log_prior(params):
    gamma, alpha, r_e, n, r_b, lnI_b = params
    #Returns 0 if all parameters are within allowed ranges
    if (0 < gamma < 5 and 1 < alpha < 100 and 0.01 < r_b < 20 and 8 < lnI_b < 28 and 22.3 < r_e < 22.8 and 5.9 < n < 6.3):
        return 0
    else:
        return -np.inf
    
def log_posterior(params, r, data_lnL, sigma):
    lp = log_prior(params)
    if not np.isfinite(lp):
        return -np.inf
    else:
        return lp+log_likelihood_2(params, r, data_lnL, sigma)

def genICs():
    #Perturbations around the given starting values
    initial_guess = np.array([0.907, 1.5, 22.3, 6.0, 1.29, 22.4])
    initial_positions = initial_guess + (1e-4 * np.random.randn(nwalkers, ndim)) #Adds random noise to starting positions
    return initial_positions


#making sure pathway is found to found galaxy input data
script_dir = os.path.dirname(__file__)
data_file_path = os.path.join(script_dir, "galaxy_input.dat")

data_r, data_lnL = np.loadtxt(data_file_path, skiprows=0, unpack=True)

#Problem 2, Q6: Setting initial conditions
nwalkers = 100 #Number of MCMC walkers
ndim = 6 #The number of parameters being fit
ICs = genICs()

#Problem 2, Q7: Setting up MCMC
nsteps = 10000
data_error = 0.1 #Fixed error sigma
sampler = emcee.EnsembleSampler(nwalkers, ndim, log_posterior, args=(data_r, data_lnL, data_error))
sampler.run_mcmc(ICs, nsteps, progress=True) #Runs the chain

#Problem 2, Q8: Walker chain plots
fig = plt.figure(figsize=(10,12))
fig.suptitle("MCMC Walker Chains for Core-Sérsic Model Parameters", fontsize=18)

for i in range(ndim):
    ax = fig.add_subplot(ndim, 1, i+1)
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)
    labels = ["$\\gamma$", "$\\alpha$", "$r_e$", "$n$", "$r_b$", "$\\ln(I_b)$"] #array for graph labels
    ax.set_ylabel(labels[i], fontsize=18)
    for j in range(nwalkers):
        ax.plot(sampler.chain[j][:,i])
    if i == ndim - 1: #Only setting x labels on bottom plots
        ax.set_xlabel("Step Number", fontsize=18)
    else:
        ax.set_xticklabels([])

plt.tight_layout()
plt.savefig('Walker_chains.png')
plt.show()

#Problem 2, Q9: Checking convergence
time = sampler.get_autocorr_time(quiet=True)
print("Autocorrelation times:", time)
print("Converged at (Nsteps > 50 * time), so does it converged at each time:", nsteps > 50 * time)

#Problem 2, Q10: Retrieving samples discarding 100 step burn in
p_sample = sampler.get_chain(flat=True, discard=100)

#Problem 2 Q11: Producing corner plot with the 6 parameters
label_style = {"fontsize": 16}
fig2 = corner.corner(p_sample, labels=labels, truths=[0.907, 1.5, 22.3, 6.0, 1.29, 22.4], label_kwargs=label_style)
fig2.suptitle("Posterior Distributions for Core-Sérsic Parameters", fontsize=18)
plt.savefig('Corner_plot.png')
plt.show()

#Problem 2, Q12: Printing best fitting parameters with uncertainties
labels_text = ["gamma", "alpha", "r_e", "n", "r_b", "ln(I_b)"] #array for print function
for i in range(ndim):
    mean_val = np.mean(p_sample[:, i]) #Mean of samples
    std_val = np.std(p_sample[:, i]) #Standard deviation (uncertainty)
    print('{0:8s} = {1:.3f} +/- {2:.3f}'.format(labels_text[i], mean_val, std_val))

#github test