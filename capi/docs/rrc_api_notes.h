/*
 * Notes added to the reference pages of functions in rrc_api.h, which is a verbatim copy of libroadrunner's header
 * and stays unchanged. Doxygen adds each block below to the named function's own page. Read by Doxygen only:
 * not a header to include.
 */

/**
 * \fn int _getNumIndFloatingSpecies(RRHandle handle)
 * \warning Internal: one of five functions libroadrunner added for its old plugin system (rrplugins), as the
 * leading underscore marks. Kept for compatibility. Returns the number of independent floating species (all
 * floating species when conservation laws are off), or -1 on error. In new code use
 * getNumberOfIndependentSpecies.
 */

/**
 * \fn int _getNumRateRules(RRHandle handle)
 * \warning Internal: one of five functions libroadrunner added for its old plugin system (rrplugins), as the
 * leading underscore marks. Kept for compatibility. Returns the number of rate rules, or -1 on error. In new code
 * use getRateRuleValues (its length is the number of rate rules).
 */

/**
 * \fn double _getTime(RRHandle handle)
 * \warning Internal: one of five functions libroadrunner added for its old plugin system (rrplugins), as the
 * leading underscore marks. Kept for compatibility. Returns the model's current time, or -1 on error. In new code
 * use getValue with the symbol "time".
 */

/**
 * \fn int _getStateVector(RRHandle handle)
 * \warning Internal: one of five functions libroadrunner added for its old plugin system (rrplugins), as the
 * leading underscore marks. Kept for compatibility. Despite its name and libroadrunner's description above, it
 * returns the size of the state vector (the rate-rule variables and the independent floating species), or -1 on
 * error, not the vector. In new code use getRatesOfChangeIds (the state vector's ids).
 */

/**
 * \fn void _getStateVectorRate(RRHandle handle, double time, double *value)
 * \warning Internal: one of five functions libroadrunner added for its old plugin system (rrplugins), as the
 * leading underscore marks. Kept for compatibility. Despite libroadrunner's description above, it returns nothing:
 * it writes the rates of the state vector at the current state and the given time into value, which must hold
 * _getStateVector(handle) doubles; on error it writes nothing and getLastError() has the message. In new code use
 * getRatesOfChange.
 */
