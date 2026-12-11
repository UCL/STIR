set(dir local_buildblock)

set (dir_LIB_SOURCES ${dir}_LIB_SOURCES)

set(${dir_LIB_SOURCES}
	Quaternion.cxx 
)

target_sources(${STIR_BUILDBLOCK_LIB} PRIVATE ${${dir_LIB_SOURCES}})

set(TARGET ${STIR_BUILDBLOCK_LIB})

# target_link_libraries(${dir} PUBLIC ${STIR_BUILDBLOCK_LIB})

