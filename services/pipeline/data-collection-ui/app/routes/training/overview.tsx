import { NavLink } from 'react-router'

import Container from '@/components/Container'
import Title from '@/components/Container/Title'

export default function TrainingOverview() {
  return (
    <Container spacing='wide'>
      <Title>No job selected</Title>
      <p className='text'>
        Select a job to follow its progress, or{' '}
        <NavLink className='underline' to='/training/new'>
          start a new one
        </NavLink>
        .
      </p>
    </Container>
  )
}
