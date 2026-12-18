import os, glob
import urllib.request
import xml.etree.ElementTree as ET
import ssl, platform

from astroquery.eso import Eso
from astropy.coordinates import SkyCoord
from functools import reduce
from astropy.time import Time
from astropy.io import fits
from astropy.table import Table
from astropy import units as U
import numpy as np 
import matplotlib.pyplot as plt 


ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS)
ssl_context.verify_mode = ssl.CERT_REQUIRED
ssl_context.check_hostname = True
ssl_context.load_default_certs()

try:
	from IPython.display import display
except:
	display = print

eso = None

def _initESO():
	global eso
	eso = Eso()
	eso.ROW_LIMIT = None # set to None to retrieve all results 

def queryESOp3(target, instrument='GRAVITY', column_filters={}, sorted_by='MJD-OBS', 
			   headers=True, verbose=False, download_data=False, cone_radius=10,
			   calibrated=True):
	"""	
	target: resolvable by SIMBAD
	cone_radius=20: search radius in arcseconds (default is 10")
	
	instrument: 'GRAVITY' (default) or 'PIONIER'

	calibrated=True, False, None: get only calibrated, uncalibrated or either

	for ALL:
	columns_filters = {'dataproduct_subtype':'calibrated', # only calibrated, (or uncalibrated)
					   'facility_name':'ESO-VLTI-A1234', # AT only
					   #'t_min': f"between {Time('2018-12-01T00:00:00').mjd} and {Time('2019-01-31T00:00:00').mjd}",
					  }
	for GRAVITY:
	columns_filters = {'em_res_power':'>4000', # only high spectral resolution
					   #'em_res_power':'between 400 and 4000', # only medium spectral resolution
					  }

	sorted_by: query or FITS header keyword to sort-by. Default is 'MJD-OBS'

	headers=True: set to false if you only want the raw query (always available as global variable _query)

	download_data=False: by default, does not download data (can be done after with 'downloadESO' function)
	"""
	global eso, _query
	if eso is None:
		_initESO()

	if type(target)==str:
		coords = SkyCoord.from_name(target)
		ra = coords.ra.deg 
		dec = coords.dec.deg 
	radius = (cone_radius*U.arcsec).to("deg").value

	if calibrated is True:
		column_filters |= {'dataproduct_subtype':'calibrated'}
	elif calibrated is False:
		column_filters |= {'dataproduct_subtype':'uncalibrated'}

	_query = eso.query_surveys(instrument, # name of the Phase 3 survey -> GRAVITY reduced data 
							  cone_ra=ra, 
							  cone_dec=dec, 
							  cone_radius=radius, 
							  column_filters=column_filters, 
							 )
	if len(_query)==0:
		print('empty query!')
		return

	if not sorted_by is None and sorted_by in _query.colnames:
		_query.sort(sorted_by)

	#print(query.colnames)

	if download_data:
		eso.retrieve_data(_query['dp_id'], destination="./"+target)

	if headers:
		hdrs = eso.get_headers(_query["dp_id"])
		hdrs = _updateHeaders(hdrs, verbose=verbose, sorted_by=sorted_by)
		return hdrs

	if verbose:
		display(_query)

	return _query

def downloadESO(dp_id, destination=None, verbose=True):
	"""
	download a list of files identified by their dp ID. Variable dp_id can be:
	- a list of dp IDs (are without '.fits' e.g. 'ADP.2025-12-17T07:37:03.444')
	- an astropy.table.Table from ESO's query
	- an astropy.table.Table from ESO FITS headers

	destination: directory where to put the files
	"""
	global eso
	if eso is None:
		_initESO()

	if type(dp_id)==str or type(dp_id)==np.str_:
		pass
	elif type(dp_id)==list or type(dp_id)==np.ndarray:
		pass
	elif type(dp_id)==Table:
		if 'ARCFILE' in dp_id.colnames:
			 dp_id = dp_id['ARCFILE']
			 dp_id = [x.split('.fits')[0] for x in dp_id]
		elif 'dp_id' in dp_id.colnames:
			dp_id = dp_id['dp_id']

	return eso.retrieve_data(dp_id, destination=destination)

def loadHeaders(directory, instrument=None, sorted_by='MJD-OBS', verbose=True):
	try:
		files = glob.glob(directory)
		res = [fits.open(f)[0].header for f in files]
	except:
		files = glob.glob(os.path.join(directory,'*fits'))
		res = [fits.open(f)[0].header for f in files]

	for i,f in enumerate(files):
		res[i]['_LOCFILE'] = f
		res[i]['LOCFILE'] = os.path.basename(f)

	if len(set([r['INSTRUME'] for r in res]))>1 and instrument is None:
		print('please specify instrument from', str(list(set([r['INSTRUME'] for r in res]))))
		return

	if not instrument is None:
		res = [r for r in res if r['INSTRUME']==instrument]

	res = Table(res)

	return _updateHeaders(res, sorted_by=sorted_by, verbose=verbose)

def _updateHeaders(headers, verbose=False, sorted_by=None, addBib=True):
	"""
	takes a astropy Table of list of FITS headers of reduced GRAVITY files, and add some keywords for clarity 
	and/or filtering.

	'headers' and be:
	- astropy.table.Table of FITS headers (astropy.io.fits.Header)
	- list of filenames 
	- search string for glob.glob()

	'sorted_by': optional sorting colummn, e.g. 'MJD-OBS'

	verbose: if True, will show the table
	
	returns an astropy table of headers, irrespective of inputs.
	"""
	if type(headers)==list:
		if type(headers[0])==fits.header.Header:
			headers = Table(headers)
		if type(headers[0])==str:
			headers = Table([fits.open(f)[0].header for f in headers])
	if type(headers)==str:
		headers = Table([fits.open(f)[0].header for f in glob.glob(headers)])

	if  'HIERARCH ESO OBS ID' in headers.colnames:
		h = 'HIERARCH '
	elif 'ESO OBS ID' in headers.colnames:
		h = ''
	
	# -- add telescope configuration:
	headers['TCONFIG'] = reduce(lambda x,y: x+'-'+y, [headers[h+'ESO ISS CONF STATION%d'%i] for i in [1,2,3,4]])
	# -- average seeing and coherence time during observations
	headers['SEEING'] = np.round(0.5*(headers[h+'ESO ISS AMBI FWHM START']+headers[h+'ESO ISS AMBI FWHM END']), 2)
	headers['TAU0_MS'] = np.round(500*(headers[h+'ESO ISS AMBI TAU0 START']+headers[h+'ESO ISS AMBI TAU0 END']), 1)
	# -- shorten keywords
	# -- round bselines (no need for mm precision):
	headers['B_MIN'] = np.int_(headers['BASE_MIN'])
	headers['B_MAX'] = np.int_(headers['BASE_MAX'])
	if 'LOCFILE' in headers.colnames:
		cols = ['LOCFILE']
	else:
		cols = []
	cols += [#'ARCFILE', 
			'OBJECT', 'DATE-OBS', 'VISCAL', 'PROG_ID', 'TCONFIG', 'B_MIN', 'B_MAX', 'SEEING', 'TAU0_MS']

	if headers['INSTRUME'][0]=='GRAVITY':
		# -- compute other metrics
		headers['MINTRATIO'] = np.min([headers[h+'ESO QC TRACKING_RATIO_FT%s'%x] for x in ['12','13','14','23','24','34']], axis=0)
		headers['FTRMS_NM'] = np.int_(np.mean([headers[h+'ESO QC PHASE_FT%s RMS'%x] for x in ['12','13','14','23','24','34']], axis=0)*1100/np.pi)
		headers['P05P95%'] = np.round(100*np.mean([headers[h+'ESO QC FLUX_FT%d P05P95'%x] for x in [1,2,3,4]], axis=0), 1)
		# -- shorten keywords
		headers['SPEC_RES'] = headers[h+'ESO INS SPEC RES']
		headers['SC_DIT'] = headers[h+'ESO DET2 SEQ1 DIT']
		headers['POLA'] = headers[h+'ESO INS POLA MODE']
		headers['TRATIO'] = headers[h+'ESO QC TRACKING_RATIO']
		headers['AO'] = headers[h+'ESO COU AO SYSTEM']
		cols += ['SPEC_RES', 'SC_DIT', 'POLA', 'MINTRATIO', 'FTRMS_NM', 'P05P95%', 'AO']
	elif headers['INSTRUME'][0]=='PIONIER':
		headers['VIS2ERR%'] = np.round(100*headers['VIS2ERR'], 1)
		headers['T3PHIERR'] = np.round(headers['T3PHIERR'], 2)
		cols += ['NUM_CHAN', 'VIS2ERR%', 'T3PHIERR']

	if headers['INSTRUME'][0] in ['GRAVITY', 'PIONIER']:
		for x in ['12','13','14','23','24','34']:
			u1 = headers[h+f'ESO ISS PBL{x} START']*np.sin(headers[h+f'ESO ISS PBLA{x} START']*np.pi/180)
			u2 = headers[h+f'ESO ISS PBL{x} END']*np.sin(headers[h+f'ESO ISS PBLA{x} END']*np.pi/180)
			v1 = headers[h+f'ESO ISS PBL{x} START']*np.cos(headers[h+f'ESO ISS PBLA{x} START']*np.pi/180)
			v2 = headers[h+f'ESO ISS PBL{x} END']*np.cos(headers[h+f'ESO ISS PBLA{x} END']*np.pi/180)
			headers[f'U{x}'] = 0.5*(u1+u2)
			headers[f'V{x}'] = 0.5*(v1+v2)

	if addBib:
		P = set(headers['PROG_ID'])
		bib = {k:getTelbib(k) for k in P}
		#headers['PUBS'] = [len(bib[p]) for p in headers['PROG_ID']]
		headers['PUBS'] = ['\n'.join(bib[p].keys()) for p in headers['PROG_ID']]
		#headers['PUBS'] = ['\n'.join([f'<a href="https://scixplorer.org/abs/{x}/abstract">{x}</a>' for x in bib[p]]) for p in headers['PROG_ID']]
		cols += ['PUBS']
		bibrefs = {}
		for k in bib:
			for x in bib[k]:
				if not x in bibrefs:
					bibrefs[x] = f'https://scixplorer.org/abs/{x}/abstract'

	if not sorted_by is None:
		if sorted_by.startswith('-') and sorted_by[1:] in headers.colnames:
			headers.sort(sorted_by[1:])
			headers = headers[::-1]
		elif sorted_by in headers.colnames:
			headers.sort(sorted_by)

	if verbose:
		display(headers[cols])
		if addBib:
			print('\n'.join([k+': '+bibrefs[k] for k in sorted(bibrefs)]))
			print()
	return headers

def plotHeaders(headers, fig=0, keys=None):
	"""
	assumed headers is a astropy.table.Table of headers

	plot on figure 'fig' (default 0)

	keys: list of keywords to plot as function of MJD
		GRAVITY: ['SEEING', 'FTRMS_NM'], also could add 'TAU0', 'MINTRATIO', etc.
		PIONIER: ['SEEING', 'T3PHIERR'], also could add 'TAU0', 'VIS2ERR', etc.

	"""
	global _axuv, _axs, _headers, _lims
	_headers = headers

	markers = ['s', 'P', 'X', 'o', 'D', 'v', '^', '>', '<', 'H']
	configs = set(headers['TCONFIG'])

	if keys is None:
		if headers['INSTRUME'][0]=='PIONIER':
			keys = ['SEEING', 'T3PHIERR']
		else:
			keys = ['SEEING', 'FTRMS_NM', 'P05P95%']

	_lims={}
	for k in ['MJD-OBS'] + keys:
		_lims[k] = min(headers[k]), max(headers[k])

	plt.close(0)

	if keys is None or len(keys)==0:
		plt.figure(0, figsize=(5, 4))
		_axuv = plt.subplot(111, aspect='equal')
		_axs = {}
	else:
		plt.figure(0, figsize=(10, 4))
		_axuv = plt.subplot(121, aspect='equal')
		_axs={}
		for i,k in enumerate(keys):
			_axs[k] = plt.subplot(len(keys), 2, 2*(i+1))
	
	_updatePlotHeaders(set_lims=True)

	plt.tight_layout()
	plt.subplots_adjust(hspace=0.02)

	for k in _axs:
		_axs[k].callbacks.connect("ylim_changed", _callbackAxes)
		_axs[k].callbacks.connect("xlim_changed", _callbackAxes)
	#plt.connect('axes_enter_event', _callbackA)
		
	return

def _callbackA(ax):
	print(f"{event.xdata=} {event.ydata=}")
	ax.plot(event.xdata, event.ydata, '.k')

def _updatePlotHeaders(set_lims=False):
	global _axuv, _axs, _headers, _lims

	markers = ['s', 'o', 'd', 'v', '^', 'h', '*']
	configs = set(_headers['TCONFIG'])
	K = [k for k in _headers.colnames if k.startswith('U') and k[1:].isdigit()]
	_axuv.cla()
	for k in _axs:
		_axs[k].cla()
	mjdmin = min(_headers['MJD-OBS'])
	mjdmax = max(_headers['MJD-OBS'])
	
	for i,c in enumerate(configs):
		w = _headers['TCONFIG']==c
		for k in _lims:
			w *= (_headers[k]>=_lims[k][0]) * (_headers[k]<=_lims[k][1])

		for j,k in enumerate(K):
			s = _axuv.scatter(_headers[k][w], _headers[k.replace('U', 'V')][w],  marker=markers[i],  
				label=c if j==0 else '', c=_headers['MJD-OBS'][w], cmap='rainbow', 
				vmin=mjdmin, vmax=mjdmax, alpha=0.5)
			_axuv.scatter(-_headers[k][w], -_headers[k.replace('U', 'V')][w],  marker=markers[i],  
						c=_headers['MJD-OBS'][w], cmap='rainbow', 
						vmin=mjdmin, vmax=mjdmax, alpha=0.5)
		for k in _axs:
			_axs[k].scatter(_headers['MJD-OBS'][w], _headers[k][w], marker=markers[i], 
					c=_headers['MJD-OBS'][w], cmap='rainbow', 
					vmin=mjdmin, vmax=mjdmax) 
	if set_lims:
		for k in _axs:
			_axs[k].set_ylim(_lims[k][0]-0.1*np.ptp(_lims[k]), 
							 _lims[k][1]+0.1*np.ptp(_lims[k]))
			_axs[k].set_xlim(mjdmin-0.1*np.ptp(_lims['MJD-OBS']),
					    	 mjdmax+0.1*np.ptp(_lims['MJD-OBS']))
	_axuv.invert_xaxis()
	_axuv.set_xlabel(r'East $\leftarrow$ u (m)')
	_axuv.set_ylabel(r'v $\rightarrow$ North (m)')
	_axuv.legend(fontsize=6)
	for i,k in enumerate(_axs):
		_axs[k].set_ylabel(k)
		_axs[k].grid(color='0.5', alpha=0.2)
		if i==len(_axs)-1:
			_axs[k].set_xlabel('MJD')
	return

def _callbackAxes(ax):
	global _axuv, _axs, _headers, _lims

	for k in _axs:
		_axs[k].callbacks.disconnect(_callbackAxes)

	_lims['MJD-OBS'] = ax.get_xlim() 

	for k in _axs:
		if ax==_axs[k]:
			_lims[k] = _axs[k].get_ylim()

	w = _headers['MJD-OBS']>0
	for k in _lims:
		w *= (_headers[k]>=_lims[k][0]) * (_headers[k]<=_lims[k][1])

	for k in ['MJD-OBS']:#_lims:
		_lims[k] = np.min(_headers[k][w]), np.max(_headers[k][w]) 

	_updatePlotHeaders(set_lims=True)
	
	for k in _axs:
		_axs[k].set_xlim(_lims['MJD-OBS'][0], _lims['MJD-OBS'][1])
		_axs[k].callbacks.connect("ylim_changed", _callbackAxes)
		_axs[k].callbacks.connect("xlim_changed", _callbackAxes)
		
	return

def getTelbib(progId):
	"""
	get references associated with progId, is any.

	progId is an ESO progID, or a list thereof

	returns a dict indexed by bibcodes 
	"""
	if not type(progId)==str and not type(progId)==np.str_:
		bib = {}
		# -- asumes iterable
		print(f"{progId=}")
		for p in progId:
			bib |= getTelbib(p)
		return bib
	
	https_handler = urllib.request.HTTPSHandler(context=ssl_context)
	opener = urllib.request.build_opener(https_handler)
	url = 'https://telbib.eso.org/api.php?programid='+progId
	
	tree = ET.parse(opener.open(url, timeout=60))
	bib = {}
	# -- number of articles
	N = int(tree.getroot()[0].text)
	if N>0:
		for child in tree.getroot()[1:]:
			tmp = {}
			for x in child: 
				if not x.text is None:
					tmp[x.tag] = x.text
				else:
					tmp[x.tag] = [z.text.strip() if type(z.text)==str else z.text for z in x]
			bib[tmp['bibcode']] = tmp
	return bib