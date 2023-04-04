import sys
import numpy as np
from astropy.io import fits
from scipy.interpolate import RectBivariateSpline
import matplotlib.pyplot as plt

period_rng = (1, 500)
n_period = 101
rp_rng = (0.4, 22)
n_rp = 101

## INPUT FILES ##                                                                                                         
datafn = sys.argv[1]
inputgrid = sys.argv[2]

period = np.logspace(np.log10(1), np.log10(500), num=15)
rp = np.logspace(np.log10(0.4), np.log10(22), num=15)
p_cent = 0.5*(period[1:] + period[:-1])
r_cent = 0.5*(rp[1:] + rp[:-1])
period_grid, rp_grid = np.meshgrid(period, rp, indexing="ij")
pc_grid, rc_grid = np.meshgrid(p_cent, r_cent, indexing="ij")
periodShape = period_grid.shape

x = np.linspace(np.log10(1), np.log10(500), num=1000)
y = np.linspace(np.log10(0.4), np.log10(22), num=1000)
xg, yg = np.meshgrid(x, y, indexing='ij')

hdulist = fits.open(inputgrid)
cumulative_array = hdulist[0].data
kiclist = np.asarray(hdulist[1].data, dtype=np.int32)
probtot = np.transpose(cumulative_array[1])
prihdr = hdulist[0].header
min_comp_period = prihdr["MINPER"]
max_comp_period = prihdr["MAXPER"]
n_comp_period = prihdr["NPER"]
min_comp_rp = prihdr["MINRP"]
max_comp_rp = prihdr["MAXRP"]
n_comp_rp = prihdr["NRP"]

period_want = np.linspace(min_comp_period, max_comp_period, n_comp_period)
rp_want = np.linspace(min_comp_rp, max_comp_rp, n_comp_rp)
period_want2d, rp_want2d = np.meshgrid(period_want, rp_want)

numCompVeInterp = RectBivariateSpline(period_want, rp_want, probtot)

summedCompleteness = numCompVeInterp(period, rp)
sC_fine = numCompVeInterp(10**x, 10**y)
sC_fine[sC_fine < 0] = 0.0

sC_fine_err = np.zeros((1000, 1000))

def kde_anywhere(Z, pmin, pmax, rmin, rmax):
		pmask = (np.where((x >= np.log10(pmin)) & (x <= np.log10(pmax)))[0][0],
				 np.where((x >= np.log10(pmin)) & (x <= np.log10(pmax)))[0][-1])
		rmask = (np.where((y >= np.log10(rmin)) & (y <= np.log10(rmax)))[0][0],
				 np.where((y >= np.log10(rmin)) & (y <= np.log10(rmax)))[0][-1])

		return(Z[pmask[0]:pmask[1]+1, rmask[0]:rmask[1]+1])

mp = np.array([1., 100.])
mr = np.logspace(np.log10(1.6), np.log10(2.5), num=100)
mp_grid, mr_grid = np.meshgrid(mp, mr, indexing='ij')

mp_c = 0.5*(mp[1:] + mp[:-1])
mr_c = 0.5*(mr[1:] + mr[:-1])

data = np.load(datafn, mmap_mode='r+')

f, (ax1, ax2) = plt.subplots(1, 2, sharey=False)
min_loc = np.zeros(data.shape[0])
for k in range(data.shape[0]):
	kde_smol = np.zeros((len(mp)-1, len(mr)-1))
	z0 = kde_anywhere(data[0]/sC_fine, mp[0], mp[0+1], mr[0], mr[0+1]).shape[1]

	for i in range(len(mp)-1):
		for j in range(len(mr)-1):
			z = kde_anywhere(data[k]/sC_fine, mp[i], mp[i+1], mr[j], mr[j+1])
			kde_smol[i, j] = np.sum(z/z.shape[1])*(np.diff(x)[0]*np.diff(y)[0])/(2*np.pi*0.1*0.01)*z0

	# now I need to calculate the minimum of the valley
	min_loc[k] = mr[np.argmin(kde_smol[0])]
	ax1.plot(mr_c, kde_smol[0], alpha=0.2, color='k')
	ax1.axvline(x=mr[np.argmin(kde_smol[0])], alpha=0.1, color='b')
	ax2.plot(y, data[k, 50, :], alpha=0.2)

print(min_loc)
print(np.mean(min_loc), np.std(min_loc))
plt.show()










