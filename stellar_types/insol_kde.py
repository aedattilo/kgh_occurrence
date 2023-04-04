import numpy as np
import multiprocessing as mp
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
import sys

stellarCatalog = sys.argv[1]#"../stellarCatalogs/dr25_stellar_supp_gaia_clean_B20_ruwe_K.txt"
pcCatalog = sys.argv[2]#'koiCatalogs/dr25_K_PCs_B20_ruwe.csv'
fn = sys.argv[3]
N = int(sys.argv[4])

insol_rng = (0.1, 3000)
n_insol = 101
period_rng = (1, 500)
n_period = 101
rp_rng = (1, 5)
n_rp = 101

## THESE ARE THE BINS WE ARE USING ##
insol = np.logspace(np.log10(3000), np.log10(0.1), num=15)
rp = np.logspace(np.log10(1), np.log10(10), num=15)
i_cent = 0.5*(insol[1:] + insol[:-1])
r_cent = 0.5*(rp[1:] + rp[:-1])
insol_grid, rp_grid = np.meshgrid(insol, rp, indexing="ij")
ic_grid, rc_grid = np.meshgrid(i_cent, r_cent, indexing="ij")
#xg = np.log10(period_grid)
#yg = np.log10(rp_grid)
#periodShape = period_grid.shape

x = np.linspace(np.log10(3000), np.log10(0.1), num=1000)
y = np.linspace(np.log10(1.), np.log10(10.), num=1000)
xg, yg = np.meshgrid(x, y, indexing='ij')

##CALCULATE INSOLATION
def mstar_from_stellarprops(rstar, logg):
	"""Gives stellar mass from the rstar and logg
	   INPUT:
		 rstar - Radius of star [Rsun]
		 logg - log surface gravity [cgs]
	   OUTPUT:
		 mstar - stellar mass [Msun]
	"""
	# Convert logg and rstar into stellar mass assuming logg_sun=4.437
	mstar = 10.0**logg * rstar**2. / 10.0**4.437
	return mstar

def earthflux_at_period(rstar, logg, teff, mstar, period):
	"""Gives equivalent solar-earth bolometric flux for a given period
	   INPUT:
		 rstar - Radius of star [Rsun]
		 logg - log surface gravity [cgs]
		 teff - Effective Temperature [K]
		 period - Orbital Period [day]
	   OUTPUT:
		 flx - Flux relative to sun-earth 
	"""
	#mstar = mstar_from_stellarprops(rstar, logg)
	# Calculate semi-major axis [AU]
	semia = mstar**(1.0/3.0) * (period/365.25)**(2.0/3.0)
	# Star bolometric luminosity in Lsun assuming teff_sun=5778.0
	lumstar = rstar**2.0 * (teff/5778.0)**4.0
	# Calculate solar earth bolometric flux ratio
	flx = lumstar / semia**2.0
	return flx

def period_at_earthflux(rstar, logg, teff, seff):
	"""Gives period for a given equivalent solar-earth bolometric flux
	   INPUT:
		 rstar - Radius of star [Rsun]
		 logg - log surface gravity [cgs]
		 teff - Effective Temperature [K]
		 seff - insolation flux relative to sun-earth flux
	   OUTPUT:
		 period - Orbital period [days]
	"""
	mstar = mstar_from_stellarprops(rstar, logg)
	# Calculate semi-major axis [AU] assuming teff_sun=5778.0
	semia = rstar * (teff/5778.0)**2 / np.sqrt(seff)
	period = ( semia / (mstar**(1.0/3.0)) )**(3.0/2.0) * 365.25
	return period

def earthflux_at_semia(rstar, logg, teff, semia):
	"""Gives equivalent solar-earth bolometric flux for a given period
	   INPUT:
		 rstar - Radius of star [Rsun]
		 logg - log surface gravity [cgs]
		 teff - Effective Temperature [K]
		 semia - Orbital semi-major axis [AU]
	   OUTPUT:
		 flx - Flux relative to sun-earth 
	"""
	mstar = mstar_from_stellarprops(rstar, logg)
	# Star bolometric luminosity in Lsun assuming teff_sun=5778.0
	lumstar = rstar**2.0 * (teff/5778.0)**4.0
	# Calculate solar earth bolometric flux ratio
	flx = lumstar / semia**2.0
	return flx

def insolation(rstar, teff, per, mstar): 
	T = teff / 5770
	p = per / 365.25
	return(rstar**2 * T**4 * p**(-4./3.) * mstar**(-2./3.))

whichRadii = "corrected"
def getRadii(catalog):
	if whichRadii == "corrected":
		return catalog.corrected_prad
	elif whichRadii == "kic":
		return catalog.koi_prad
	else:
		raise ValueError('Bad whichRadii string')

def gauss_2D(x, y, amp, mux, muy, sigx, sigy):
	return(amp * np.exp(-0.5 * (((x - mux) / sigx)**2 + ((y - muy) / sigy)**2)))

def make_kde(xg, yg, sigx, sigy, per, rad, r):
	Z = np.zeros(xg.shape)
	g = np.zeros(xg.shape)
	count = 0
	C = 0

	for i in range(len(per)):
		g = gauss_2D(xg, yg, r[i],
					np.log10(per[i]), 
					np.log10(rad[i]),
					sigx[i],
					sigy[i])

		#g = g/max(g.flatten())
		#print(np.trapz(np.trapz(g, x), y)/(2*np.pi*0.1*0.01))
		Z += g
		C += sigx[i]*sigy[i]
	#C = C/len(kois)

	#print(np.trapz(np.trapz(Z), x), y)/(2*np.pi*C)
	return(Z)

def sample(pcStars, rel=True):
	# Re-seed the random number generator
	np.random.seed()
	if rel==True:
		s = np.random.choice(len(pcStars), len(pcStars), replace=True)
		r = pcStars.totalReliability.iloc[s].values
	else:
		s = np.random.choice(len(pcStars), len(pcStars), 
			p=pcStars.totalReliability/np.sum(pcStars.totalReliability), replace=True)
		r = np.zeros(len(pcStars)) + 1.0

	insols = pcStars.insol.iloc[s].values
	radii = pcStars.corrected_prad.iloc[s].values
	
	sx = np.zeros(radii.shape[0]) + 0.05
	sy = np.zeros(radii.shape[0]) + 0.05

	# Return item index
	return make_kde(xg, yg, sx, sy, insols, radii, r)

def _parallel_mc(iter=100, pcStars=None, rel=True):
	pool = mp.Pool(4)

	future_res = np.array([pool.apply_async(sample, (pcStars, rel,)) for _ in range(iter)])
	print(future_res.shape)
	res = np.array([f.get() for f in future_res])
	print(res.shape)

	return res

def parallel_monte_carlo(iter=100, pcStars=None, rel=True):
	samples = _parallel_mc(iter, pcStars, rel)
	print(samples.shape)
	print(samples[0].shape)

	o = np.median(samples, axis=0)
	o_std = np.std(samples, axis=0)
	print(o.shape)

	plt.figure()
	plt.plot(y, o[50, :], color='k')

	for i in range(len(samples)):
		plt.plot(y, samples[i, 50, :], alpha=0.5)
	plt.fill_between(y, o[50, :]-o_std[50, :], o[50, :]+o_std[50, :], alpha=0.2, color='k')

	#plt.figure()
	#plt.hist(np.median(samples, axis=1))
	Cc = np.trapz(np.trapz(o, x), y)/(2*np.pi*0.05*0.05*len(pcStars))

	print(Cc)

	oc = o/Cc
	print(np.trapz(np.trapz(oc, x), y)/(2*np.pi*0.05*0.05*len(pcStars)))

	plt.figure()
	plt.pcolormesh(xg, yg, np.sum(samples, axis=0)/100, shading='auto')
	plt.colorbar()

	return samples

if __name__ == "__main__":

	stellarTargets = pd.read_csv(stellarCatalog)
	print(stellarTargets.columns)
	base_kois = pd.read_csv(pcCatalog)
	m = (period_rng[0] <= base_kois.koi_period) & (base_kois.koi_period <= period_rng[1])
	thisRadii = getRadii(base_kois)
	m &= np.isfinite(thisRadii) & (rp_rng[0] <= thisRadii) & (thisRadii <= rp_rng[1])
		
	kois = pd.DataFrame(base_kois[m])
	#kois = kois[:10]
	print(len(kois))

	kois['kepid'] = kois['kepid_x']
	pcStars = pd.merge(kois, stellarTargets, how='left', on='kepid')
	pcStars['insol'] = insolation(pcStars.radius_x, pcStars.teff_x, pcStars.koi_period, pcStars.mass)
	kois = kois.dropna()
	kois['insol'] = insolation(pcStars.radius_x, pcStars.teff_x, pcStars.koi_period, pcStars.mass)

	plt.figure()
	plt.scatter(kois.koi_period, kois.corrected_prad, s=2, c=kois.insol)
	plt.xscale('log')
	plt.yscale('log')

	plt.figure()
	plt.scatter(kois.insol, kois.corrected_prad, s=2, c=kois.koi_period)
	plt.xlim(5000, 0.1)
	plt.xscale('log')
	plt.yscale('log')
	#plt.show()

	print(datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
	s10 = parallel_monte_carlo(iter=N, pcStars=pcStars, rel=True)
	print(datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
	np.save(fn+".npy", s10)
	#parallel_monte_carlo(iter=10, pcStars=pcStars, rel=False)

#plt.show()



###############
#python insol_kde.py ../stellarCatalogs/dr25_stellar_supp_gaia_clean_B20_ruwe_FGK.txt koiCatalogs/dr25_FGK_PCs_B20_ruwe.csv /Volumes/emma/KDE/insol/out0223_FGK_insol_100 100; \
#python insol_kde.py ../stellarCatalogs/dr25_stellar_supp_gaia_clean_B20_ruwe_F.txt koiCatalogs/dr25_F_PCs_B20_ruwe.csv /Volumes/emma/KDE/insol/out0223_F_insol_100 100; \
#python insol_kde.py ../stellarCatalogs/dr25_stellar_supp_gaia_clean_B20_ruwe_G.txt koiCatalogs/dr25_G_PCs_B20_ruwe.csv /Volumes/emma/KDE/insol/out0223_G_insol_100 100; \
#python insol_kde.py ../stellarCatalogs/dr25_stellar_supp_gaia_clean_B20_ruwe_K.txt koiCatalogs/dr25_K_PCs_B20_ruwe.csv /Volumes/emma/KDE/insol/out0223_K_insol_100 100;







