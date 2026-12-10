!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \note
!>      If parallel mode is distributed certain combination of
!>      "in_use" and "in_space" can not be used.
!>      For performance reasons it would be better to have the loops
!>      over g-vectors in the gather/scatter routines in new subprograms
!>      with the actual arrays (also the addressing) in the parameter list
!> \par History
!>      JGH (29-Dec-2000) : Changes for parallel use
!>      JGH (13-Mar-2001) : added timing calls
!>      JGH (26-Feb-2003) : OpenMP enabled
!>      JGH (17-Nov-2007) : Removed mass arrays
!>      JGH (01-Dec-2007) : Removed and renamed routines
!>      03.2008 [tlaino] : Splitting pw_types into pw_types and pw_methods
!> \author apsi
! **************************************************************************************************
MODULE pw_types

   USE ISO_C_BINDING,                   ONLY: C_ASSOCIATED,&
                                              C_F_POINTER,&
                                              C_LOC,&
                                              C_NULL_PTR,&
                                              C_PTR,&
                                              C_SIZE_T
   USE cp_log_handling,                 ONLY: cp_to_string
   USE kinds,                           ONLY: dp
   USE offload_api,                     ONLY: offload_free_pinned_if_host,&
                                              offload_get_chosen_device,&
                                              offload_malloc_pinned_mem
   USE pw_grid_types,                   ONLY: pw_grid_type
   USE pw_grids,                        ONLY: pw_grid_release,&
                                              pw_grid_retain
#include "../base/base_uses.f90"

   IMPLICIT NONE

   #:include 'pw_types.fypp'

   PRIVATE
   #:for space in pw_spaces
      #:for kind in pw_kinds
         PUBLIC :: pw_${kind}$_${space}$_type, pw_${kind}$_${space}$_p_type
      #:endfor
   #:endfor

   #:for space in pw_spaces
      #:for kind, type in zip(pw_kinds, pw_types)
! **************************************************************************************************
         TYPE pw_${kind}$_${space}$_type
            ${type}$, CONTIGUOUS, POINTER :: array => NULL()
            TYPE(pw_grid_type), POINTER :: pw_grid => NULL()
         CONTAINS
            PROCEDURE, PUBLIC, NON_OVERRIDABLE :: create => pw_create_${kind}$_${space}$
            PROCEDURE, PUBLIC, NON_OVERRIDABLE :: release => pw_release_${kind}$_${space}$
         END TYPE pw_${kind}$_${space}$_type

! **************************************************************************************************
         TYPE pw_${kind}$_${space}$_p_type
            TYPE(pw_${kind}$_${space}$_type), POINTER :: pw => NULL()
         END TYPE pw_${kind}$_${space}$_p_type
      #:endfor
   #:endfor

   CHARACTER(LEN=*), PARAMETER, PRIVATE :: moduleN = 'pw_types'
   LOGICAL, PARAMETER, PRIVATE :: debug_this_module = .FALSE.

CONTAINS
   #:for space in pw_spaces
      #:for kind, type in zip(pw_kinds, pw_types)
! **************************************************************************************************
!> \brief releases the given pw
!> \param pw the pw to release
!> \par History
!>      04.2003 created [fawzi]
!> \author fawzi
!> \note
!>      see doc/ReferenceCounting.html
! **************************************************************************************************
         SUBROUTINE pw_release_${kind}$_${space}$ (pw)
            CLASS(pw_${kind}$_${space}$_type), INTENT(INOUT)   :: pw

            IF (ASSOCIATED(pw%array)) THEN
               IF (SIZE(pw%array) > 0) THEN
                  IF (offload_free_pinned_if_host(C_LOC(pw%array)) /= 0) THEN
                     NULLIFY (pw%array)
                  ELSE
                     DEALLOCATE (pw%array)
                  END IF
               ELSE
                  DEALLOCATE (pw%array)
               END IF
            END IF
            CALL pw_grid_release(pw%pw_grid)
         END SUBROUTINE pw_release_${kind}$_${space}$

! **************************************************************************************************
!> \brief allocates and initializes pw_r3d_rs_type
!> \param pw the type that will bw allocated and initialized
!> \param pw_grid ...
!> \param array_ptr pointer with to data
!> \par History
!>      11.2003 created [fawzi]
!> \author fawzi
! **************************************************************************************************
         SUBROUTINE pw_create_${kind}$_${space}$ (pw, pw_grid, array_ptr)
            CLASS(pw_${kind}$_${space}$_type), INTENT(INOUT)   :: pw
            TYPE(pw_grid_type), INTENT(IN), POINTER            :: pw_grid
            ${type}$, CONTIGUOUS, INTENT(IN), OPTIONAL, POINTER :: array_ptr

            CHARACTER(LEN=*), PARAMETER :: routineN = 'pw_create_${kind}$'

            INTEGER                                            :: handle, ierr
            INTEGER(KIND=C_SIZE_T)                             :: nbytes
            TYPE(C_PTR)                                        :: cptr
            #:if kind[1]=="3"
            ${type}$, CONTIGUOUS, POINTER                      :: tmp_ptr
            INTEGER                                            :: n1, n2, n3
            #:endif

            CALL timeset(routineN, handle)

            ! Ensure a clean grid to prevent memory leaks
            CALL pw%release()

            pw%pw_grid => pw_grid
            CALL pw_grid_retain(pw%pw_grid)

            #:if kind[1]=="1"
            IF (PRESENT(array_ptr)) THEN
            IF (ASSOCIATED(array_ptr)) THEN
               CPASSERT(SIZE(array_ptr) == pw%pw_grid%ngpts_cut_local)
               pw%array(1:pw%pw_grid%ngpts_cut_local) => array_ptr
            END IF
            END IF
            IF (.NOT. ASSOCIATED(pw%array)) THEN
               #:if kind[0]=="r"
               nbytes = INT(pw%pw_grid%ngpts_cut_local, KIND=C_SIZE_T)*8_C_SIZE_T
               #:else
               nbytes = INT(pw%pw_grid%ngpts_cut_local, KIND=C_SIZE_T)*16_C_SIZE_T
               #:endif
               IF (nbytes >= 1048576_C_SIZE_T .AND. offload_get_chosen_device() >= 0) THEN
                  cptr = C_NULL_PTR
                  ierr = offload_malloc_pinned_mem(cptr, nbytes)
                  IF (ierr == 0 .AND. C_ASSOCIATED(cptr)) THEN
                     CALL C_F_POINTER(cptr, pw%array, [pw%pw_grid%ngpts_cut_local])
                  END IF
               END IF
               IF (.NOT. ASSOCIATED(pw%array)) ALLOCATE (pw%array(pw%pw_grid%ngpts_cut_local))
            END IF
            #:elif kind[1]=="3"
            ASSOCIATE (bounds => pw%pw_grid%bounds_local)
               IF (PRESENT(array_ptr)) THEN
                  IF (ASSOCIATED(array_ptr)) THEN
                     IF (ALL(bounds(1, :) <= bounds(2, :))) THEN
                        CPASSERT(ALL(LBOUND(array_ptr) == bounds(1, :)))
                        CPASSERT(ALL(UBOUND(array_ptr) == bounds(2, :)))
                     END IF
                     pw%array => array_ptr
                  END IF
               END IF
               IF (.NOT. ASSOCIATED(pw%array)) THEN
                  n1 = MAX(0, bounds(2, 1) - bounds(1, 1) + 1)
                  n2 = MAX(0, bounds(2, 2) - bounds(1, 2) + 1)
                  n3 = MAX(0, bounds(2, 3) - bounds(1, 3) + 1)
                  #:if kind[0]=="r"
                  nbytes = INT(n1, KIND=C_SIZE_T)*INT(n2, KIND=C_SIZE_T)*INT(n3, KIND=C_SIZE_T)*8_C_SIZE_T
                  #:else
                  nbytes = INT(n1, KIND=C_SIZE_T)*INT(n2, KIND=C_SIZE_T)*INT(n3, KIND=C_SIZE_T)*16_C_SIZE_T
                  #:endif
                  IF (nbytes >= 1048576_C_SIZE_T .AND. offload_get_chosen_device() >= 0) THEN
                     cptr = C_NULL_PTR
                     ierr = offload_malloc_pinned_mem(cptr, nbytes)
                     IF (ierr == 0 .AND. C_ASSOCIATED(cptr)) THEN
                        CALL C_F_POINTER(cptr, tmp_ptr, [n1, n2, n3])
                        pw%array(bounds(1, 1):bounds(2, 1), &
                                 bounds(1, 2):bounds(2, 2), &
                                 bounds(1, 3):bounds(2, 3)) => tmp_ptr
                     END IF
                  END IF
                  IF (.NOT. ASSOCIATED(pw%array)) THEN
                     ALLOCATE (pw%array( &
                               bounds(1, 1):bounds(2, 1), &
                               bounds(1, 2):bounds(2, 2), &
                               bounds(1, 3):bounds(2, 3)))
                  END IF
               END IF
            END ASSOCIATE
            #:endif
            CALL timestop(handle)
         END SUBROUTINE pw_create_${kind}$_${space}$
      #:endfor
   #:endfor

END MODULE pw_types
