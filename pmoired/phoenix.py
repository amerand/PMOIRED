import urllib.request
import os, glob
import numpy as np
from astropy.io import fits
import pickle
from scipy.ndimage import gaussian_filter1d

URL = 'https://phoenix.astro.physik.uni-goettingen.de/data/HiResFITS/PHOENIX-ACES-AGSS-COND-2011'

# -- where PHOENIX data are saved: 
_dirdata = os.path.join(os.path.expanduser('~'), '.pmrd', 'PHOENIX')

allFiles, allLogg, allTeff, maxTeff, WL = None, None, None, None, None
# -- this one is hard coded
allMetal = np.array([-4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1.0])
file_wavelength = 'WAVE_PHOENIX-ACES-AGSS-COND-2011.fits'

def setDataDirectory(newdirdata=None, verbose=True): 
    global _dirdata, WL, file_wavelength, allFiles, allLogg, allTeff, maxTeff, allMetal

    if newdirdata is None:
        newdirdata = _dirdata    
        
    if not os.path.exists(newdirdata):
        if verbose:
            print('creating directory', newdirdata)
        os.mkdir(newdirdata)
        
    # -- load wavelength         
    if not os.path.exists(os.path.join(newdirdata, file_wavelength)):
        if verbose:
            print('downloading', file_wavelength)
        url = URL.split('PHOENIX')[0]+'/'+file_wavelength
        data = urllib.request.urlopen(url).read()
        if verbose:
            print('  writing', os.path.join(newdirdata, file_wavelength))
        with open(os.path.join(newdirdata, file_wavelength), 'wb') as f:
            f.write(data)
        if verbose:
            print('  done')
    if verbose:
        print('loading', os.path.join(newdirdata, file_wavelength))

    with fits.open(os.path.join(newdirdata, file_wavelength)) as h:
        WL = h[0].data*1e-4 # in um

    # -- load or download Teff / logg grid
    filename = os.path.join(newdirdata, 'GRID_TEFF_LOGG.pckl')
    if not os.path.exists(filename):
        if verbose:
            print('getting Teff/Logg grid')
        allFiles, allLogg, allTeff, maxTeff = {}, {}, {}, {}
        for m in allMetal:
            allFiles |= {m: getFilesList(m)}
            allLogg |= {m: np.array(sorted(set([k[1] for k in allFiles[m]])))}
            allTeff |= {m: np.array(sorted(set([k[0] for k in allFiles[m]])))}
            # -- max Teff for a given logg
            maxTeff |= {m:{g:max([k[0] for k in allFiles[m] if k[1]==g]) for g in allLogg[m]}}
        if verbose:
            print('  saving as', filename)
        with open(filename, 'wb') as h:
            pickle.dump((allFiles, allLogg, allTeff, maxTeff), h)
    else:
        if verbose:
            print('  loading', filename)
        with open(filename, 'rb') as h:
            allFiles, allLogg, allTeff, maxTeff = pickle.load(h)
    _dirdata = newdirdata

    grids = glob.glob(os.path.join(_dirdata, '*um-*um_R*.pckl'))
    models = glob.glob(os.path.join(_dirdata, 'lte*.fits'))

    if verbose :
        print(f"{len(models)} models found")
        if len(grids):
            print(f'found available grids in {__name__}._dirdata = {_dirdata}')
            for g in grids:
                print(' ', g)
        else:
            print('no grid found')
    return

def file2Key(f, withMetal=False):
    """
    returns (Teff, logg)
    """
    k = [float(f.split('lte')[1].split('-')[0])]
    if '+' in f:
        k.append(float(f.split('-')[1].split('+')[0]))
        if withMetal:
            k.append(float(f.split('+')[1].split('.PH')[0]))
    else:
        k.append(float(f.split('-')[1])) 
        if withMetal:
            k.append(-float(f.split('-')[2].split('.PH')[0]))
    return tuple(k)

def makeFileName(Teff, logg, metal=0.0, verbose=False):
    s = '-' if metal<=0 else '+'
    return f"lte{Teff:05.0f}-{logg:.2f}{s}{np.abs(metal):.1f}.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits"

def makeFileURL(Teff, logg, metal=0.0):
    global URL
    return URL+'/Z%s%.1f/'%('-' if metal<=0 else '%2B', np.abs(metal))+makeFileName(Teff, logg, metal)

def getTeffLoggMetal(Teff, logg, metal=0.0, verbose=False, force=False):
    global URL, _dirdata
    filename = os.path.join(_dirdata, makeFileName(Teff, logg, metal))

    #verbose = verbose or (metal==0.5)

    if force or not os.path.exists(filename):
        if verbose:
            print('downloading...', end=' ')
        url = makeFileURL(Teff, logg, metal)
        if verbose:
            print(url)
        data = urllib.request.urlopen(url).read()
        if verbose:
            print('  writing', filename)
        with open(filename, 'wb') as f:
            f.write(data)
        return filename
    else:
        return None

def getFilesList(metal=0, verbose=False, retKeys=True):
    """
    get all files from https://phoenix.astro.physik.uni-goettingen.de/data/HiResFITS/PHOENIX-ACES-AGSS-COND-2011

    for a given metalicity
        only for metalicities in [-4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1.0]
    """
    if metal<=0:    
        url = URL+'/'+'Z-%.1f'%np.abs(metal)
    else:
        url = URL+'/'+'Z%2B'+'%.1f'%metal
    if verbose:
        print(f'{url=}')

    data = urllib.request.urlopen(url).read()
    files = [l.split('href="')[1].split('"')[0].replace('%2B', '+') for l in data.decode().split('\n') if 'PHOENIX' in l and '.fits' in l]
    if retKeys:
        # -- key by Teff, logg
        return {file2Key(f):f for f in files}
    else:
        return files
   
def continuum(WL, SP, width=15e-4):
    """
    hacky way to compute continuum for *noiseless* synthetic spectra
    """
    res = np.zeros(len(WL))
    for i in range(len(WL)):
        res[i] = np.max(SP[np.abs(WL-WL[i])<width/2])
    return res

# -- default for GRAVITY HR
_ip_wlmin = 1.95
_ip_wlmax = 2.42
_ip_R = 9000 
_ip_metal = 0.0
_ip_data = None

def initInterpolator(wlmin=None, wlmax=None, R=None, metal=None, dirdata=None, verbose=True, 
    Tmin=None, Tmax=None, loggmin=None, loggmax=None, addFiles=None, savefile=None):
    """
    will go through the PHOENIX models in 'dirdata' and will create a grid of models
    to interpolate, and with store the in a save file (see below for default format).

    wlmin, wlmax: wavelength range, in um
    R: resolution BEFORE the wavelength kernel is applied! e.g. for GRAVITY in high resolution mode, 
        the pixel resolution is ~8200 (~4000 when the wavelengtgh kernel of ~2 is taken into account)
        for use at least 8200. 9000 is a good number.

    metal: metalicity (default will be 0)

    dirdata: where the models are

    Tmin, Tmax: Teff range for creating grid (by default will use all the models found)
    loggmin, loggmax: logg range for creating the grid (by default will use all the models found)

    -or-

    savefile: 'GRID_*met*_*wlmin*um_*wlmax*um_R*reso*.pckl'
        met: metalicity 
        wlmin, wlmax: min and max wavelength in microns
        reso: resolution BEFORE the wavelength kernel is applied!

    eg. for GRAVITY high resolution (R~4000, wl kernel~2):
        GRID_-0.0_1.9500um-2.4200um_R9000.pckl

    the first word (here GRID) can be whatether you like, but without '_'
    """
    global _ip_wlmin, _ip_wlmax, _ip_R, _ip_metal, _ip_data, WL, _dirdata, allMetal, allFiles

    #if verbose:
    #    print('initInterpolator')

    if Tmin is None:
        Tmin = 0        
    if Tmax is None:
        Tmax = 1e6
    if loggmin is None:
        loggmin = 0        
    if loggmax is None:
        loggmax = 1e6

    if not dirdata is None or allFiles is None:
        setDataDirectory(dirdata)

    if not savefile is None and os.path.exists(os.path.join(_dirdata, savefile)):
        savefile = os.path.join(_dirdata, savefile)

    # -- in case this is the first call and not files match the selection
    getAtLeastOneFile = False

    if not savefile is None and os.path.exists(savefile):
        _ip_metal = float(os.path.basename(savefile).split('_')[1])
        _ip_wlmin = float(os.path.basename(savefile).split('_')[2].split('um')[0])
        _ip_wlmax = float(os.path.basename(savefile).split('_')[2].split('-')[1].split('um')[0])
        _ip_R = float(os.path.basename(savefile).split('_R')[1].split('.')[0])
        _init = True
        _justLoad = True
    else:
        _justLoad = False
        _init = False
        if not (wlmin is None and wlmax is None and R is None):
            _ip_wlmin = wlmin
            _ip_wlmax = wlmax
            _ip_R = R
            _ip_metal = metal
            _init = True   

        savefile = 'GRID_'
        if _ip_metal is None:
            if metal is None:
                _ip_metal = 0.0
            else:
                _ip_metal = metal
            
        if _ip_metal<=0:
            savefile += '-%.1f_'%np.abs(_ip_metal)
        else:
            savefile += '+%.1f_'%np.abs(_ip_metal)

        savefile += '%.4fum-%.4fum_R%.0f.pckl'%(_ip_wlmin, _ip_wlmax, _ip_R)
        savefile = os.path.join(_dirdata, savefile)
        getAtLeastOneFile = True

    # -- possible metalicities
    M = np.array(allMetal)
    _ip_metal = M[np.argmin(np.abs(_ip_metal-M))]

    #if verbose:
    #    print(f"{_ip_wlmin=} {_ip_wlmax=} {_ip_R=} {_ip_metal}")

    if _ip_data is None:
        _init = True
    
    if _init:    
        if os.path.exists(savefile):
            if verbose:
                print('restoring', savefile)
            with open(savefile, 'rb') as f:
                _ip_data = pickle.load(f)
            if _justLoad:
                return
        else:
            if verbose:
                print('preparing object')
            _ip_data = {'metal':_ip_metal,
                        'wlmin':_ip_wlmin,
                        'wlmax':_ip_wlmax,
                        'R':_ip_R,
                        'w':(WL>=_ip_wlmin)*(WL<=_ip_wlmax),
                        'flux':{}, 'nsp':{}}
            # -- reduce data size 
            #_ip_data['WL'] = WL[_ip_data['w']]
            _ip_data['WL'] = np.linspace(_ip_wlmin, _ip_wlmax, 
                                int(4*(_ip_wlmax-_ip_wlmin)/(0.5*(_ip_wlmax+_ip_wlmin))*_ip_R))

            # wl/dwl = R -> dwl = wl/R 
        
    files = os.listdir(_dirdata)
    files = [f for f in files if f.startswith('lte') and f.endswith('.fits') and file2Key(f, withMetal=True)[2]==_ip_metal]

    if len(files)==0 and getAtLeastOneFile:
        Teff, logg = 6500, 4.0
        if not Tmin is None:
            Teff = allTeff[_ip_metal][allTeff[_ip_metal]>=Tmin][0]
        elif not Tmax is None:
            Teff = allTeff[_ip_metal][allTeff[_ip_metal]<=Tmax][0]
        if not loggmin is None:
            logg = allLogg[_ip_metal][allLogg[_ip_metal]>=loggmin][0]
        elif not loggmax is None:
            logg = allLogg[_ip_metal][allLogg[_ip_metal]<=loggmax][0]
        files.append(makeFileName(Teff, logg, _ip_metal))
        if verbose:
            print(f'adding default files {files=}')
        getTeffLoggMetal(Teff, logg, _ip_metal)

    # if verbose:
    #     print(f"{files=}")

    _add = 0
    if not addFiles is None:
        files = [f for f in files if f in addFiles or os.path.join(_dirdata, f) in addFiles]

    for i,f in enumerate(files):
        k = file2Key(f) # key in Teff, logg
        if not k in _ip_data['flux'] and k[0]>=Tmin and k[0]<=Tmax and k[1]>=loggmin and k[1]<=loggmax: 
            if verbose:
                print('  adding %3d/%3d'%(i+1, len(files)), f)
            with fits.open(os.path.join(_dirdata, f)) as h:
                _ip_data['flux'][k] = h[0].data[_ip_data['w']]
            #_c = continuum(WL[_ip_data['w']], _ip_data['flux'][k])
            _ip_data['flux'][k] = gaussian_filter1d(_ip_data['flux'][k], 
                                            0.5*np.mean(WL[_ip_data['w']]/np.gradient(WL[_ip_data['w']]))/_ip_R)
            #_ip_data['nsp'][k] = _ip_data['flux'][k]/_c
            _ip_data['flux'][k] = np.interp(_ip_data['WL'], WL[_ip_data['w']], _ip_data['flux'][k])
            #_ip_data['nsp'][k] = np.interp(_ip_data['WL'], WL[_ip_data['w']], _ip_data['nsp'][k])
            _add += 1

    if _add>0:
        if verbose:
            print('saving', savefile)
        with open(savefile, 'wb') as f:
            pickle.dump(_ip_data, f)
    else:
        #if verbose:
        #    print('no files added')
        pass

    return

_wideInterpolator = False  
def interpolator(Teff, logg, metal=0, verbose=False, dirdata=None, type='nsp'):
    """
    type: 'flux' or 'nsp' for normalised spectrum (default)
    """
    global allFiles, allLogg, allTeff, maxTeff, _ip_data, _dirdata, allMetal, _wideInterpolator

    if not dirdata is None:
        setDataDirectory(dirdata)

    # -- closest metalicity
    m = allMetal[np.argmin(np.abs(np.array(allMetal)-metal))]
    #print(m, allFiles.keys())
    if not m in allFiles:
        allFiles[m] = getFilesList(m)
        allLogg[m] = {0.0: np.array(sorted(set([k[1] for k in allFiles[m]])))}
        allTeff[m] = {0.0: np.array(sorted(set([k[0] for k in allFiles[m]])))}
        maxTeff[m] = {g:max([k[0] for k in allFiles[m] if k[1]==g]) for g in allLogg[m]}

    if _wideInterpolator:
        _logg = allLogg[m] 
    else:
        # -- make sure we do not use models too far to interpolate
        _logg = np.array([g for g in allLogg[m] if Teff<maxTeff[m][g]+200])
    
    dg = np.abs(logg - _logg)
    s = np.argsort(dg)
    logg1 = float(_logg[s[0]])
    logg2 = float(_logg[s[1]])
    
    Teff1 = np.array(list(set([k[0] for k in allFiles[m] if k[1]==logg1])))
    d1 = np.abs(Teff-Teff1)
    Teff1 = (float(Teff1[np.argsort(d1)[0]]), float(Teff1[np.argsort(d1)[1]]))
    
    Teff2 = np.array(list(set([k[0] for k in allFiles[m] if k[1]==logg2])))
    d2 = np.abs(Teff-Teff2)
    Teff2 = (float(Teff2[np.argsort(d2)[0]]), float(Teff2[np.argsort(d2)[1]]))

    K = [(Teff1[0], logg1, m), (Teff1[1], logg1, m), (Teff2[0], logg2, m), (Teff2[1], logg2, m)]
    addAny = []
    for k in K:
        if not (k[0], k[1]) in _ip_data['flux']:
            filename = getTeffLoggMetal(k[0], k[1], k[2], verbose=verbose, force=True)
        else:
            filename = None
        if not filename is None: 
            addAny.append(filename)
            
    if len(addAny) or _ip_data is None:
        initInterpolator(verbose=True, addFiles=sorted(addAny))
    
    if verbose:
        print(logg1, Teff1, logg2, Teff2)
    try:
        F1 = _ip_data[type][(Teff1[0], logg1)] + (Teff-Teff1[0])*\
                    (_ip_data[type][(Teff1[1], logg1)]-_ip_data[type][(Teff1[0], logg1)])/(Teff1[1]-Teff1[0])
    except:
        F1 = None
    try:
        F2 = _ip_data[type][(Teff2[0], logg2)] + (Teff-Teff2[0])*\
                    (_ip_data[type][(Teff2[1], logg2)]-_ip_data[type][(Teff1[0], logg2)])/(Teff2[1]-Teff2[0])
    except:
        F2 = None

    if not F1 is None:
        if not F2 is None:
            return F1 + (logg-logg1)*(F2-F1)/(logg2-logg1)
        else:
            return F1 
    else:
        if not F2 is None:
            return F2
        else:
            print("can't interpolate?", Teff1, Teff2, logg1, logg2)
            return None
    