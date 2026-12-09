set(dir local_motion_buildblock)

set (dir_LIB_SOURCES ${dir}_LIB_SOURCES)

set(${dir_LIB_SOURCES}
	RigidObject3DTransformation.cxx
        Transform3DObjectImageProcessor.cxx
        NonRigidObjectTransformationUsingBSplines.cxx
	transform_3d_object.cxx
)

target_sources(${STIR_BUILDBLOCK_LIB} PRIVATE ${${dir_LIB_SOURCES}})

set(TARGET ${STIR_BUILDBLOCK_LIB})

#target_link_libraries(${dir} PUBLIC ${STIR_BUILDBLOCK_LIB} local_buildblock)

