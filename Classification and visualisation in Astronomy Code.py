import numpy as np
import matplotlib.pyplot as plt
import os
import emcee
import corner
from astropy import units as u, constants as const
from astropy.modeling import models, fitting
from astropy.io import fits
from specutils import Spectrum1D
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn import metrics, tree
from sklearn.model_selection import cross_validate
from sklearn.model_selection import KFold, StratifiedKFold

#------------------------------------------------------------------
# PROBLEM 1: Dwarf galaxy or star cluster
#------------------------------------------------------------------

# --- Quesstion 1: Running MCMC analysis

#Defining the Log-likelihood function assuming a gaussian distribution
def log_likelihood(params, velocity, velocity_err):
   mu, sigma = params
   #Calulate variance including measurement error
   sigma2 =  (sigma**2)+(velocity_err**2)
   #Log-likelihood formula for Gaussian
   lnL = -0.5*np.sum((((velocity-mu)**2)/(sigma2)) + np.log(2*np.pi*(sigma2)))
   return lnL

#Defining the prior: sigma must be positive and mu is unconstrained
def log_prior(params):
   mu, sigma = params
   if sigma <= 0:
      return -np.inf
   else:
      return 0

#Defining the posterior: sum of log-likelihood and log-prior
def log_posterior(params, velocity, velocity_err):
   lp = log_prior(params)
   if not np.isfinite(lp):
      return -np.inf
   else:
      return lp+log_likelihood(params, velocity, velocity_err)

#Function to generate initial position for the walkers
def genICs(inital_mu, inital_sigma, nwalkers, ndim):
    #Perturbations around the given starting values
    initial_guess = np.array([inital_mu, inital_sigma])
    initial_positions = initial_guess + (1e-1 * np.random.randn(nwalkers, ndim)) #Adds random noise to starting positions
    return initial_positions

np.random.seed(16052005) #Fixed seed for reproducibility

#Load the velocity data from file
script_dir = os.path.dirname(__file__)
data_file_path = os.path.join(script_dir, "object_data.txt")
object_id, velocity, velocity_err = np.loadtxt(data_file_path, skiprows=1, unpack=True)

#Setting initial conditions
nwalkers = 100 #Number of MCMC walkers
ndim = 2 #The number of parameters being fit
initial_mu = np.mean(velocity)
initial_sigma = np.std(velocity)
ICs = genICs(initial_mu, initial_sigma, nwalkers, ndim)

#Setting up MCMC
nsteps = 10000
sampler = emcee.EnsembleSampler(nwalkers, ndim, log_posterior, args=(velocity, velocity_err))
sampler.run_mcmc(ICs, nsteps, progress=True) #Runs the chain

#Walker chain plots to visualise mixing
fig = plt.figure(figsize=(10,12))
for i in range(ndim):
    ax = fig.add_subplot(ndim, 1, i+1)
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)
    labels = [r"$\mu$ [km/s]", r"$\sigma$ [km/s]"] #array for graph labels
    ax.set_ylabel(labels[i], fontsize=18)
    for j in range(nwalkers):
        ax.plot(sampler.chain[j][:,i])
    if i == ndim - 1: #Only setting x labels on bottom plots
        ax.set_xlabel("Step Number", fontsize=18)
    else:
        ax.set_xticklabels([])

plt.tight_layout()
plt.savefig('Walker_chains_2.png')
plt.show()

#Checking convergence using autocorrelation time
time = sampler.get_autocorr_time(quiet=True)
if np.all(nsteps > 50*time):
   print("Chain is converged according to tau")

#Retrieving samples discarding burn in (first half of chain)
nburn = int(nsteps/2)
p_sample = sampler.get_chain(flat=True, discard=nburn)

#Producing corner plot with the 2 parameters
label_style = {"fontsize": 16}
fig2 = corner.corner(p_sample, labels=labels, label_kwargs=label_style)
plt.savefig('Corner_plot_2.png')
plt.show()

#Printing best fitting parameters with uncertainties (median and 16th/84th percentiles)
labels_text = ["Mu", "Sigma"] #array for print function
for i in range(ndim):
    p_16, p_50, p_84 = np.percentile(p_sample[:, i], [16, 50, 84])
    print(f'{labels_text[i]} = {p_50:.2f} (+{p_84-p_50:.2f}/-{p_50-p_16:.2f})')

# --- Question 2: Measuring mass-to-light ratio and classification 

#Covert MCMC samples to Astropy units
velocity_dispersion_samples = (p_sample[:, 1])*(u.km/u.s)
systemic_velocity = (np.mean(p_sample[:, 0]))*(u.km/u.s)

#Constants provided in coursework
A = 580*(u.M_sun/(u.pc*((u.km/u.s)**2)))
r_half = 71*u.pc
Luminosity = (4*(10**3))*u.L_sun

#Calculate mass within half-light radius
M_half = A*r_half*(velocity_dispersion_samples**2)
#Calculate mass-to-light ratio distribution
M_L_ratio = M_half/Luminosity
M_L_vals = M_L_ratio.to(u.M_sun/u.L_sun).value
#Determine median and errors for M/L
p16, p50, p84 = np.percentile(M_L_vals, [16, 50, 84])
print(f'M/L = {p50:.2f} (+{p84-p50:.2f}/-{p50-p16:.2f})')

#Mkaing the ratio dimensionless so that it can be tested agaist threshold
if p50 > 10:
   print('This object is a dwarf galaxy')
else:
   print('This object is a GC')

# --- Question 3: Visualisation of the spectrum

#Load spectrum FITS file
data_file_path_2 = os.path.join(script_dir, 'spec1d.LeoV1.016.15007.fits')
f = fits.open(data_file_path_2)
wavelength = f[2].data.field('LAMBDA').flatten()
flux = f[2].data.field('SPEC').flatten()
f.close()

#Creates a mask to remove high values of wavelength
mask = wavelength < 8700
wavelength = wavelength[mask]
flux = flux[mask]

#Fit a continuum using Chebyshev polynomial
fit = fitting.LinearLSQFitter()
line_init = models.Chebyshev1D(7)
cont = fit(line_init, wavelength, flux)

#Normalise the flux
norm_flux = flux/cont(wavelength) * u.dimensionless_unscaled
RGB_spec = Spectrum1D(spectral_axis = wavelength*u.AA, flux = norm_flux)
RGB_orig = Spectrum1D(spectral_axis = wavelength*u.AA, flux = flux*u.dimensionless_unscaled)

#Shift spectrum to rest frame using systemic velocity
c_kms = const.c.to("km/s")
new_lam = (wavelength*u.AA)/(1+(systemic_velocity/c_kms))
shifted = Spectrum1D(spectral_axis=new_lam, flux=norm_flux)

#Plot raw vs continuum and the final shifted/normalised spectrum
f, ax = plt.subplots(2,1, sharex=False)
ax[0].plot(wavelength, flux, c='teal', label='Raw spectrum')
ax[0].plot(wavelength, cont(wavelength), c='mediumturquoise', label='Continuum')
ax[0].set_ylabel(r'Flux (counts/hour)', fontsize=14)
ax[0].legend()

ax[1].step(shifted.spectral_axis, shifted.flux, c='blueviolet', label='Shifted and Normalised spectrum')
ca_triplet = [8498, 8542, 8662] #Defines Calcium triplet
for wave in ca_triplet:
    ax[1].axvline(x=wave, color='red', linestyle=':', alpha=0.6, linewidth=1.5, label='Theoretical Ca Triplets' if wave == 8498 else "")
ax[1].set_xlabel(r'$\lambda\,(\AA)$', fontsize=14)
ax[1].set_xlim(8450, 8700)
ax[1].set_ylabel(r'Norm Flux', fontsize=14)
ax[1].legend()

plt.savefig('Spectrums.png')
plt.show()

#-----------------------------------------------------------------------------------
# PROBLEM 2: Using Machine Learning to classify star clusters and dwarf galaxies
#----------------------------------------------------------------------------------

# --- Question 1: Visualisation of datasset

#Load learning and testing datasets
data_file_path_3 = os.path.join(script_dir, 'local-group-objects.csv')
data_file_path_4 = os.path.join(script_dir, 'local-group-candidates.csv')

learning_data = pd.read_csv(data_file_path_3)
candidate_data = pd.read_csv(data_file_path_4)

#Separate known galaxies and clusters
galaxies = learning_data[learning_data['o_class'] == 1]
clusters = learning_data[learning_data['o_class'] == 0]

#Plot r_h vs M_v to visualise separation of classes
plt.scatter(galaxies['r_h'], galaxies['M_V'], color='steelblue', label='Dwarf Galaxies', edgecolors='k', alpha=0.7, marker='d')
plt.scatter(clusters['r_h'], clusters['M_V'], color='coral', label='Globular Clusters', edgecolors='k', alpha=0.7)
plt.scatter(candidate_data['r_h'], candidate_data['M_V'], color='limegreen', label='Unknown Candidates', edgecolors='k', alpha=0.7, marker='d')
plt.ylabel('Absolute Magnitude')
plt.gca().invert_yaxis() #Magnitude scale is inverted
plt.xlabel('Half-light Radius (pc)')
plt.xscale('log')
plt.grid(True, linestyle='--', alpha=0.5)
plt.title('Classification of Star Clusters vs Dwarf Galaxies')
plt.legend()
plt.savefig('Clusters_vs_Galaxy1.png')
plt.show()

# --- Quesstion 2: Model construction

#Prepare featuress and targets
final_features = learning_data[['M_V', 'r_h']]
targets = learning_data['o_class']

#Split into training and testing sets
Xtrain, Xtest, ytrain, ytest = train_test_split(final_features, targets, random_state=2)

#Initialise and fit the decision tree classsifier
model = DecisionTreeClassifier(random_state=5)
model.fit(Xtrain, ytrain)

#Visualise the desicion tree
plt.figure(figsize=(10, 6))
tree.plot_tree(model, feature_names=['M_V', 'r_h'], class_names=['globular', 'galaxy'], rounded=True, fontsize=10)
plt.savefig('Tree.png')
plt.show()

#Print performance metrics
print("Train score:", metrics.accuracy_score(ytrain, model.predict(Xtrain)))
print("Test score:", metrics.accuracy_score(ytest, model.predict(Xtest))) 
print("Dummy performance:", metrics.accuracy_score(ytest, np.zeros(len(ytest))))
print("Precision: ",metrics.precision_score(ytest,model.predict(Xtest)))
print("Recall: ",metrics.recall_score(ytest,model.predict(Xtest)))

#Function to plot confusion matrix
def plot_confusion_matrix(cm, classes, normalize=False, cmap=plt.cm.Blues):
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        print('Normalised confusion matrix')
    else:
        print('Confusion matrix, without normalisation')
    plt.figure(figsize=(8,7))
    print(cm)
    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, fontsize=16)
    plt.yticks(tick_marks, classes, rotation=90, fontsize=16, verticalalignment='center')
    fmt = '.2f' if normalize else 'd'
    thresh = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], fmt), horizontalalignment='center', verticalalignment='center', color='green' if i == j else 'red', fontsize = 30)
    plt.ylabel('True label', fontsize=16)
    plt.xlabel('Predicted label', fontsize=16)
    plt.tight_layout()
    plt.savefig('Confusion_Matrix.png')

#Generate the plot confusion matrix for the test set
cm = metrics.confusion_matrix(ytest,model.predict(Xtest))
plot_confusion_matrix(cm, ['Globular Cluster', 'Galaxy'], cmap=plt.cm.Pastel2)

# --- Question 3: Validation 

#Define cross-validation (CV) strategies
cv1 = KFold(n_splits=5)
cv2 = KFold(shuffle=True, n_splits=5, random_state=5)
cv3 = StratifiedKFold(shuffle=True, n_splits=5, random_state=5)

#Perform CV and print statistics
for cv_name, cvs in zip(["cv1", "cv2", "cv3"], [cv1, cv2, cv3]):
    print(cv_name)
    for name in ['precision', 'recall']:
        scores = cross_validate(DecisionTreeClassifier(random_state=5), final_features, targets, cv=cvs, scoring=name)
        print(f"{name}: mean={scores['test_score'].mean():.3f} +/- error(std)={scores['test_score'].std():.3f}")
    scores = cross_validate(DecisionTreeClassifier(random_state=5), final_features, targets, cv=cvs, scoring='recall', return_train_score = True )
    print(f"Test recall={scores['test_score'].mean():.3f} train recall={scores['train_score'].mean():.3f}")

#Bias-variance trade-off analysis: loop over trees
depths = range(1, 6)
train_scores = []
cv_scores = []

for d in depths:
    results = cross_validate(DecisionTreeClassifier(max_depth=d, random_state=5), final_features, targets, cv = cv3, scoring='accuracy', return_train_score=True)
    train_scores.append(results['train_score'].mean())
    cv_scores.append(results['test_score'].mean())

#Plot training vs validation accuracy
plt.figure(figsize=(10, 6))
plt.plot(depths, train_scores, 'o-', label='Training Accuracy', color='blue')
plt.plot(depths, cv_scores, 's-', label='Validation Accuracy', color='green')

# Find the best depth (highest validation score)
best_depth_index = np.argmax(cv_scores)
best_depth = depths[best_depth_index]

plt.axvline(best_depth, color='r', linestyle='--', label=f'Best Depth = {best_depth}')
plt.xlabel('Max Tree Depth', fontsize=16)
plt.ylabel('Accuracy', fontsize=16)
plt.title('Bias-Variance Trade-off Analysis')
plt.legend(fontsize=16)
plt.grid(True, linestyle='--', alpha=0.5)
plt.xticks(depths, fontsize=16) # Show all integer ticks
plt.yticks(fontsize=16)
plt.savefig('Bias_Variance.png')
plt.show()

print("Optimal Tree Depth found:", best_depth)

# --- Question 4: Application to unknown candidates

#Retrain model with the optimal depth found in validation step
final_model = DecisionTreeClassifier(max_depth=best_depth, random_state=5)
final_model.fit(final_features, targets)

#Predict classes for unkwown candidates
candidate_features = candidate_data[['M_V', 'r_h']]
candidate_predictions = final_model.predict(candidate_features)

#Store results
candidate_data['predicted_class'] = candidate_predictions
candidate_data['label'] = candidate_data['predicted_class'].apply(lambda x: 'Galaxy' if x == 1 else 'Globular Cluster')

print('Number of galaxies:', len(candidate_data[candidate_data['predicted_class'] == 1]))

#Visualise final predictions on scatter plot
galaxies2 = candidate_data[candidate_data['predicted_class'] == 1]
clusters2 = candidate_data[candidate_data['predicted_class'] == 0]

plt.scatter(galaxies['r_h'], galaxies['M_V'], color='steelblue', label='Dwarf Galaxies', edgecolors='k', alpha=0.7, marker='d')
plt.scatter(clusters['r_h'], clusters['M_V'], color='coral', label='Globular Clusters', edgecolors='k', alpha=0.7)
plt.scatter(galaxies2['r_h'], galaxies2['M_V'], color='gold', label='Dwarf Galaxies prediction', edgecolors='k', alpha=1, marker='d')
plt.scatter(clusters2['r_h'], clusters2['M_V'], color='limegreen', label='Globular Clusters prediction', edgecolors='k', alpha=0.7)

plt.ylabel('Absolute Magnitude')
plt.gca().invert_yaxis()
plt.xlabel('Half-light Radius (pc)')
plt.xscale('log')
plt.grid(True, linestyle='--', alpha=0.5)
plt.title('Classification of Star Clusters vs Dwarf Galaxies after ML module application')
plt.legend()
plt.savefig('Cluster_vs_galaxy2.png')
plt.show()